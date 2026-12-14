import { isPrivateRejection } from './evidence.ts'
import type { Store } from './store.ts'

export type SftMessage =
  | { role: 'system' | 'user'; content: string; loss_mask: 0 }
  | {
      role: 'assistant'
      content: string | null
      reasoning_content?: string
      tool_calls?: { id: string; type: 'function'; function: { name: string; arguments?: string } }[]
      loss_mask: 1
    }
  | { role: 'tool'; tool_call_id: string; content: string; loss_mask: 0 }

export type TraceValidity = 'valid' | 'malformed-tool-args' | 'incomplete'

export type TraceUsage = { inputTokens?: number; outputTokens?: number; totalTokens?: number; cacheReadTokens?: number; cacheWriteTokens?: number }
type MutationFields = { candidateRef?: string; receiptRef?: string; mutantRef?: string; mutantReceiptRef?: string; path?: string; replacement?: string; violation?: string; args?: Record<string, unknown> }

export type ParsedMutationOutcome =
  | ({ status: 'accepted' | 'rejected'; accepted: boolean } & MutationFields)
  | ({ status: 'error'; accepted: false; executionError: string } & MutationFields)
  | { status: 'not-run'; accepted: false; reason: 'verifier-rejected' | 'verifier-error' | 'arg-error'; args?: Record<string, unknown> }
  | { status: 'missing-result'; accepted: false; args?: Record<string, unknown> }

export type ParsedSubmitOutcome = {
  status: 'submitted' | 'verifier-rejected' | 'verifier-error' | 'mutation-accepted' | 'mutation-error' | 'private-rejected' | 'arg-error' | 'missing-result'
  mutation?: ParsedMutationOutcome
  receiptRef?: string
  deliveryRef?: string
  passed?: boolean
}

export type EscalationKind = 'report_spec_conflict' | 'reopen_child' | 'reopen_upstream' | 'request_split'
export const ESCALATION_TOOLS: ReadonlySet<string> = new Set<EscalationKind>(['report_spec_conflict', 'reopen_child', 'reopen_upstream', 'request_split'])

export type ParsedEscalationOutcome = { kind: EscalationKind; accepted: boolean; args: Record<string, unknown>; childKey?: string; upstreamKey?: string; result?: Record<string, unknown> }
export type ParsedRepairOutcome = { accepted: boolean; childKey?: string; revision?: number; mutationReplayRef?: string; args: Record<string, unknown>; result?: Record<string, unknown> }
export type ParsedPlannerDecision =
  | { kind: 'commit_leaf'; accepted: boolean }
  | { kind: 'commit_partition'; accepted: boolean; children?: string[] }
  | { kind: 'commit_verifier'; accepted: boolean; childKey?: string }

export type ParsedToolCall = { id: string; name: string; rawArguments?: string; args: Record<string, unknown>; malformed: boolean }
export type ParsedToolResult = {
  toolCallId: string
  toolName: string
  time?: number
  rawContent: string
  isError: boolean
  parsedJson: Record<string, unknown> | null
  unwrappedError: string
  submitOutcome?: ParsedSubmitOutcome
  escalationOutcome?: ParsedEscalationOutcome
  repairOutcome?: ParsedRepairOutcome
  plannerDecision?: ParsedPlannerDecision
}

export type ParsedTraceEvent =
  | { kind: 'system' | 'user'; time?: number; text: string }
  | { kind: 'assistant'; time?: number; model?: string; text: string; reasoning: string; toolCalls: ParsedToolCall[]; usage?: TraceUsage; error?: unknown; retries: Record<string, unknown>[] }
  | { kind: 'tool-result'; time?: number; toolCallId: string; rawContent: string; isError: boolean; parsedJson: Record<string, unknown> | null; unwrappedError: string }

export type ParsedTrace = {
  header: { model?: string; reasoningEffort?: string }
  events: ParsedTraceEvent[]
  messages: SftMessage[]
  toolResults: Map<string, ParsedToolResult>
  validity: TraceValidity
  hasCompaction: boolean
}

const MUTATION_STR_KEYS = ['candidateRef', 'receiptRef', 'mutantRef', 'mutantReceiptRef', 'path', 'replacement', 'violation'] as const
const USAGE_NUM_KEYS = ['inputTokens', 'outputTokens', 'totalTokens', 'cacheReadTokens', 'cacheWriteTokens'] as const

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const optStr = (v: unknown): string | undefined => (typeof v === 'string' && v.length > 0 ? v : undefined)
const optNum = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) ? v : undefined)

function tryParseObject(text: string): Record<string, unknown> | null {
  try {
    const parsed: unknown = JSON.parse(text)
    return isRecord(parsed) ? parsed : null
  } catch {
    return null
  }
}

function extractTrailingJson(text: string): Record<string, unknown> | null {
  const idx = text.indexOf('{')
  return idx >= 0 ? tryParseObject(text.slice(idx)) : null
}

function extractMutationFields(rec: Record<string, unknown>, args?: Record<string, unknown>): MutationFields {
  const fields: MutationFields = {}
  for (const key of MUTATION_STR_KEYS) {
    const val = optStr(rec[key])
    if (val) fields[key] = val
  }
  if (args) fields.args = args
  return fields
}

function parseSubmittedMutation(raw: unknown, mutArgs?: Record<string, unknown>): ParsedMutationOutcome | undefined {
  if (!isRecord(raw)) return undefined
  const accepted = raw.accepted === true
  return { ...extractMutationFields(raw, mutArgs), status: accepted ? 'accepted' : 'rejected', accepted }
}

/** Strip DSH's ToolArgsError wrapper so verifier/mutation tool failures parse consistently. */
export function unwrapToolError(content: unknown): string {
  return typeof content === 'string' ? content.replace(/^Error: invalid arguments:\s*/, '') : ''
}

export function classifySubmitResult(
  callArgs: Record<string, unknown>,
  malformedArgs: boolean,
  rawContent: string | null,
  isError: boolean,
): ParsedSubmitOutcome {
  const mutArgs = !malformedArgs && isRecord(callArgs.mutation) ? callArgs.mutation : undefined
  if (rawContent === null) {
    return { status: 'missing-result', ...(mutArgs ? { mutation: { status: 'missing-result', accepted: false, args: mutArgs } } : {}) }
  }
  const parsed = isError ? null : tryParseObject(rawContent)
  if (parsed) {
    const receiptRef = optStr(parsed.receiptRef)
    const deliveryRef = optStr(parsed.deliveryRef)
    const refs = { ...(receiptRef ? { receiptRef } : {}), ...(deliveryRef ? { deliveryRef } : {}) }
    const status = optStr(parsed.status)
    if (status === 'submitted') {
      const mutation = parseSubmittedMutation(parsed.mutation, mutArgs)
      return { status: 'submitted', ...(mutation ? { mutation } : {}), ...refs, passed: true }
    }
    if (status === 'mutation-accepted') {
      const mutObj = isRecord(parsed.mutation) ? parsed.mutation : {}
      return { status: 'mutation-accepted', mutation: { ...extractMutationFields(mutObj, mutArgs), status: 'accepted', accepted: true }, ...(receiptRef ? { receiptRef } : {}), passed: false }
    }
    if (status === 'mutation-error') {
      const mutObj = isRecord(parsed.mutation) ? parsed.mutation : {}
      const executionError = optStr(mutObj.executionError) ?? optStr(parsed.feedback) ?? 'mutation verifier execution error'
      return { status: 'mutation-error', mutation: { ...extractMutationFields(mutObj, mutArgs), status: 'error', accepted: false, executionError }, ...(receiptRef ? { receiptRef } : {}), passed: false }
    }
    if (status === 'verifier-rejected' || status === 'verifier-error') {
      return { status, ...(mutArgs ? { mutation: { status: 'not-run', accepted: false, reason: status, args: mutArgs } } : {}), ...(receiptRef ? { receiptRef } : {}), passed: false }
    }
    if (status === 'private-rejected' || isPrivateRejection(parsed)) {
      return { status: 'private-rejected', ...(deliveryRef ? { deliveryRef } : {}), passed: false }
    }
    if (parsed.submitted === true) {
      const mutation = parseSubmittedMutation(parsed.mutation, mutArgs)
      return { status: 'submitted', ...(mutation ? { mutation } : {}), ...refs, ...(typeof parsed.passed === 'boolean' ? { passed: parsed.passed } : {}) }
    }
    if (parsed.submitted === false && parsed.passed === false) return { status: 'verifier-error', passed: false }
  }

  const unwrapped = unwrapToolError(rawContent)
  if (unwrapped.startsWith('Verifier accepted the mutation.')) {
    const trailing = extractTrailingJson(unwrapped)
    const receiptRef = trailing ? optStr(trailing.receiptRef) : undefined
    return { status: 'mutation-accepted', mutation: { ...extractMutationFields(trailing ?? {}, mutArgs), status: 'accepted', accepted: true }, ...(receiptRef ? { receiptRef } : {}), passed: false }
  }
  if (unwrapped.startsWith('Mutation verifier execution error:')) {
    const trailing = extractTrailingJson(unwrapped)
    const idx = unwrapped.indexOf('{')
    const detail = (idx >= 0 ? unwrapped.slice(0, idx) : unwrapped).slice('Mutation verifier execution error:'.length).trim()
    const receiptRef = trailing ? optStr(trailing.receiptRef) : undefined
    return { status: 'mutation-error', mutation: { ...extractMutationFields(trailing ?? {}, mutArgs), status: 'error', accepted: false, executionError: detail || 'mutation verifier execution error' }, ...(receiptRef ? { receiptRef } : {}), passed: false }
  }
  if (unwrapped.startsWith('Spec Verifier failed')) {
    const exitMatch = /\bexit=([^\s,)]+)/.exec(unwrapped)
    const isVerErr = /\btimedOut=true\b/.test(unwrapped) || (exitMatch !== null && exitMatch[1] !== '10' && exitMatch[1] !== '0')
    const status = isVerErr ? 'verifier-error' : 'verifier-rejected'
    return { status, ...(mutArgs ? { mutation: { status: 'not-run', accepted: false, reason: status, args: mutArgs } } : {}), passed: false }
  }
  return {
    status: 'arg-error',
    ...(mutArgs ? { mutation: { status: 'not-run', accepted: false, reason: 'arg-error', args: mutArgs } } : {}),
  }
}

export function classifyToolResult(
  toolName: string,
  callArgs: Record<string, unknown>,
  malformedArgs: boolean,
  rawContent: string,
  isError: boolean,
  toolCallId = '',
  time?: number,
): ParsedToolResult {
  const parsedJson = tryParseObject(rawContent)
  const result: ParsedToolResult = {
    toolCallId,
    toolName,
    ...(time !== undefined ? { time } : {}),
    rawContent,
    isError,
    parsedJson,
    unwrappedError: isError ? unwrapToolError(rawContent) : '',
  }
  if (toolName === 'submit') {
    result.submitOutcome = classifySubmitResult(callArgs, malformedArgs, rawContent, isError)
  } else if (ESCALATION_TOOLS.has(toolName)) {
    const childKey = optStr(parsedJson?.childKey) ?? optStr(callArgs.childKey)
    const upstreamKey = optStr(parsedJson?.upstreamKey) ?? optStr(callArgs.upstreamKey)
    result.escalationOutcome = {
      kind: toolName as EscalationKind,
      accepted: !isError && parsedJson !== null,
      args: callArgs,
      ...(childKey ? { childKey } : {}),
      ...(upstreamKey ? { upstreamKey } : {}),
      ...(parsedJson ? { result: parsedJson } : {}),
    }
  } else if (toolName === 'commit_repair') {
    const childKey = optStr(parsedJson?.repaired)
    const revision = optNum(parsedJson?.revision)
    const mutationReplayRef = optStr(parsedJson?.mutationReplayRef)
    result.repairOutcome = {
      accepted: !isError && childKey !== undefined,
      ...(childKey ? { childKey } : {}),
      ...(revision !== undefined ? { revision } : {}),
      ...(mutationReplayRef ? { mutationReplayRef } : {}),
      args: callArgs,
      ...(parsedJson ? { result: parsedJson } : {}),
    }
  } else if (toolName === 'commit_leaf') {
    result.plannerDecision = { kind: 'commit_leaf', accepted: !isError && parsedJson?.committed === 'leaf' }
  } else if (toolName === 'commit_partition') {
    const children = Array.isArray(parsedJson?.children)
      ? parsedJson.children.filter((c): c is string => typeof c === 'string')
      : undefined
    result.plannerDecision = {
      kind: 'commit_partition',
      accepted: !isError && parsedJson?.proposed === 'partition',
      ...(children ? { children } : {}),
    }
  } else if (toolName === 'commit_verifier') {
    const childKey = optStr(parsedJson?.committed)
    result.plannerDecision = { kind: 'commit_verifier', accepted: !isError && childKey !== undefined, ...(childKey ? { childKey } : {}) }
  }
  return result
}

function joinBlocks(blocks: readonly unknown[], kind: 'text' | 'reasoning'): string {
  const parts: string[] = []
  for (const block of blocks) {
    if (isRecord(block) && block.type === kind) parts.push(typeof block.text === 'string' ? block.text : '')
  }
  return parts.join('\n')
}

function parseUsage(raw: unknown): TraceUsage | undefined {
  if (!isRecord(raw)) return undefined
  const usage: TraceUsage = {}
  for (const key of USAGE_NUM_KEYS) {
    const val = optNum(raw[key])
    if (val !== undefined) usage[key] = val
  }
  return Object.keys(usage).length ? usage : undefined
}

export function traceValidity(messages: readonly SftMessage[]): TraceValidity {
  const pending = new Set<string>()
  const ids = new Set<string>()
  let user = false
  let assistant = false
  let malformedArgs = false
  for (const m of messages) {
    if (m.role === 'tool') {
      if (!pending.delete(m.tool_call_id)) return malformedArgs ? 'malformed-tool-args' : 'incomplete'
      continue
    }
    if (pending.size) return malformedArgs ? 'malformed-tool-args' : 'incomplete'
    if (m.role === 'user' && m.content) user = true
    if (m.role !== 'assistant') continue
    if (!user || (!m.content && !m.tool_calls?.length && !m.reasoning_content)) return 'incomplete'
    assistant = true
    for (const call of m.tool_calls ?? []) {
      if (!call.id || ids.has(call.id) || !call.function.name) return 'incomplete'
      if (typeof call.function.arguments !== 'string' || !tryParseObject(call.function.arguments)) malformedArgs = true
      ids.add(call.id)
      pending.add(call.id)
    }
  }
  if (!assistant || pending.size) return 'incomplete'
  return malformedArgs ? 'malformed-tool-args' : 'valid'
}

export const complete = (messages: readonly SftMessage[]): boolean => traceValidity(messages) === 'valid'

function parseToolCallBlock(block: Record<string, unknown>): ParsedToolCall {
  const id = typeof block.id === 'string' ? block.id : ''
  const name = typeof block.name === 'string' ? block.name : ''
  const rawArguments = typeof block.arguments === 'string' ? block.arguments : undefined
  if (rawArguments !== undefined) {
    const parsed = tryParseObject(rawArguments)
    return parsed
      ? { id, name, rawArguments, args: parsed, malformed: false }
      : { id, name, rawArguments, args: { _raw: rawArguments }, malformed: true }
  }
  if (isRecord(block.arguments)) {
    return { id, name, rawArguments: JSON.stringify(block.arguments), args: block.arguments, malformed: false }
  }
  return { id, name, args: { _raw: block.arguments ?? null }, malformed: true }
}

export function parseTrace(jsonl: string): ParsedTrace {
  const header: { model?: string; reasoningEffort?: string } = {}
  const events: ParsedTraceEvent[] = []
  const messages: SftMessage[] = []
  const toolResults = new Map<string, ParsedToolResult>()
  const callMeta = new Map<string, ParsedToolCall>()
  let pendingRetries: Record<string, unknown>[] = []
  let hasCompaction = false

  for (const raw of jsonl.split('\n')) {
    const line = raw.trim()
    if (!line) continue
    const ev = JSON.parse(line) as { type?: unknown; time?: unknown; data?: unknown; surface?: unknown }
    const type = typeof ev.type === 'string' ? ev.type : ''
    const time = optNum(ev.time)
    const data = isRecord(ev.data) ? ev.data : {}
    if (type.startsWith('compaction/') || type.includes('compaction') || (isRecord(ev.surface) && ev.surface.kind === 'replace')) {
      hasCompaction = true
    }
    if (type === 'request/header') {
      const cfg = isRecord(data.header) && isRecord(data.header.config) ? data.header.config : null
      if (cfg) {
        const model = optStr(cfg.model)
        const effort = optStr(cfg.reasoningEffort)
        if (model) header.model = model
        if (effort) header.reasoningEffort = effort
      }
    } else if (type === 'llm/retry') {
      pendingRetries.push(data)
    } else if (type === 'system/message') {
      const msg = isRecord(data.message) ? data.message : {}
      const text = joinBlocks(Array.isArray(msg.content) ? msg.content : [], 'text')
      events.push({ kind: 'system', ...(time !== undefined ? { time } : {}), text })
      messages.push({ role: 'system', content: text, loss_mask: 0 })
    } else if (type === 'user/message') {
      const blocks = Array.isArray(data.content)
        ? data.content
        : isRecord(data.message) && Array.isArray(data.message.content) ? data.message.content : []
      const text = joinBlocks(blocks, 'text')
      events.push({ kind: 'user', ...(time !== undefined ? { time } : {}), text })
      messages.push({ role: 'user', content: text, loss_mask: 0 })
    } else if (type === 'assistant/message') {
      const msg = isRecord(data.message) ? data.message : {}
      const blocks = Array.isArray(msg.content) ? msg.content : []
      const text = joinBlocks(blocks, 'text')
      const reasoning = joinBlocks(blocks, 'reasoning')
      const toolCalls: ParsedToolCall[] = []
      for (const block of blocks) {
        if (!isRecord(block) || block.type !== 'tool-call') continue
        const parsedCall = parseToolCallBlock(block)
        toolCalls.push(parsedCall)
        if (parsedCall.id) callMeta.set(parsedCall.id, parsedCall)
      }
      const model = isRecord(msg.source) ? optStr(msg.source.model) : undefined
      const usage = parseUsage(data.usage)
      const retries = pendingRetries
      pendingRetries = []
      events.push({
        kind: 'assistant',
        ...(time !== undefined ? { time } : {}),
        ...(model ? { model } : {}),
        text,
        reasoning,
        toolCalls,
        ...(usage ? { usage } : {}),
        ...(data.error !== undefined ? { error: data.error } : {}),
        retries,
      })
      const sftCalls = toolCalls.map((c) => ({
        id: c.id,
        type: 'function' as const,
        function: { name: c.name, ...(c.rawArguments !== undefined ? { arguments: c.rawArguments } : {}) },
      }))
      messages.push({
        role: 'assistant',
        content: text || null,
        ...(reasoning ? { reasoning_content: reasoning } : {}),
        ...(sftCalls.length ? { tool_calls: sftCalls } : {}),
        loss_mask: 1,
      })
    } else if (type === 'tool/result') {
      const msg = isRecord(data.message) ? data.message : {}
      const toolCallId = typeof msg.toolCallId === 'string' ? msg.toolCallId : ''
      const rawContent = joinBlocks(Array.isArray(msg.content) ? msg.content : [], 'text')
      const isError = msg.isError === true || rawContent.startsWith('Error: invalid arguments:')
      const meta = callMeta.get(toolCallId)
      const parsedResult = classifyToolResult(meta?.name ?? '', meta?.args ?? {}, meta?.malformed ?? false, rawContent, isError, toolCallId, time)
      events.push({
        kind: 'tool-result',
        ...(time !== undefined ? { time } : {}),
        toolCallId,
        rawContent,
        isError,
        parsedJson: parsedResult.parsedJson,
        unwrappedError: parsedResult.unwrappedError,
      })
      messages.push({ role: 'tool', tool_call_id: toolCallId, content: rawContent, loss_mask: 0 })
      if (toolCallId && meta) toolResults.set(toolCallId, parsedResult)
    }
  }

  if (jsonl.length && !messages.length) throw new Error('DSH trace contains no recognized message events')
  return { header, events, messages, toolResults, validity: traceValidity(messages), hasCompaction }
}

export function classifyMessages(messages: readonly SftMessage[]): ParsedToolResult[] {
  const calls = new Map<string, { name: string; args: Record<string, unknown>; malformed: boolean }>()
  const results: ParsedToolResult[] = []
  for (const msg of messages) {
    if (msg.role === 'assistant') {
      for (const call of msg.tool_calls ?? []) {
        const raw = call.function.arguments
        const parsed = typeof raw === 'string' ? tryParseObject(raw) : null
        if (call.id) calls.set(call.id, { name: call.function.name, args: parsed ?? {}, malformed: parsed === null })
      }
      continue
    }
    if (msg.role !== 'tool') continue
    const call = msg.tool_call_id ? calls.get(msg.tool_call_id) : undefined
    const isError = !call || msg.content.startsWith('Error: invalid arguments:')
    results.push(
      classifyToolResult(call?.name ?? '', call?.args ?? {}, call?.malformed ?? true, msg.content, isError, msg.tool_call_id),
    )
  }
  return results
}

export const parseDshTrace = (jsonl: string): SftMessage[] => parseTrace(jsonl).messages

export function readRunTraces(store: Store, runId: string): Map<string, ParsedTrace> {
  const traces = new Map<string, ParsedTrace>()
  for (const session of store.listSessions(runId)) {
    if (session.traceRef) traces.set(session.id, parseTrace(store.readBlob(session.traceRef).toString('utf8')))
  }
  return traces
}

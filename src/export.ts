import { writeFileSync } from 'node:fs'
import { canonicalize } from 'json-canonicalize'
import { rootEvidence } from './evidence.ts'
import { sessionStarts, type SessionStart } from './provenance.ts'
import { verifierReceipt, type SessionRole, type TaskNode } from './schema.ts'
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

export type SpecAlignment =
  | 'superseded'
  | 'aligned'
  | 'local-pass-root-fail'
  | 'repaired-aligned'
  | 'failed'

export type ExportedTrajectory = {
  runId: string
  sessionId: string
  nodeId: string
  nodeKey: string
  nodeDepth: number
  nodeKind: TaskNode['kind'] | null
  nodeState: TaskNode['state'] | null
  finalState: TaskNode['state']
  finalKind: TaskNode['kind']
  revision: number | null
  finalRevision: number
  childRevisions: number
  sessionStart: SessionStart | null
  role: SessionRole
  provider: string
  model: string
  rootVerdict: string
  specAlignment: SpecAlignment
  sftEligible: boolean
  tools: unknown[]
  messages: SftMessage[]
}

type TraceBlock =
  | { type: 'text'; text?: string }
  | { type: 'reasoning'; text?: string }
  | { type: 'tool-call'; id?: string; name?: string; arguments?: string }

function joinText(blocks: readonly TraceBlock[] | undefined): string {
  return (blocks ?? [])
    .filter((b): b is { type: 'text'; text?: string } => b.type === 'text')
    .map((b) => b.text ?? '')
    .join('\n')
}

export function parseDshTrace(jsonl: string): SftMessage[] {
  const messages: SftMessage[] = []
  for (const raw of jsonl.split('\n')) {
    const line = raw.trim()
    if (!line) continue
    const ev = JSON.parse(line) as { type?: string; data?: Record<string, unknown> }
    const data = ev.data ?? {}
    if (ev.type === 'system/message') {
      const msg = data.message as { content?: TraceBlock[] } | undefined
      messages.push({ role: 'system', content: joinText(msg?.content), loss_mask: 0 })
    } else if (ev.type === 'user/message') {
      const blocks =
        (data.content as TraceBlock[] | undefined) ??
        ((data.message as { content?: TraceBlock[] } | undefined)?.content)
      messages.push({ role: 'user', content: joinText(blocks), loss_mask: 0 })
    } else if (ev.type === 'assistant/message') {
      const msg = data.message as { content?: TraceBlock[] } | undefined
      const blocks = msg?.content ?? []
      const text = joinText(blocks)
      const reasoning = blocks
        .filter((b): b is { type: 'reasoning'; text?: string } => b.type === 'reasoning')
        .map((b) => b.text ?? '')
        .join('\n')
      const calls = blocks
        .filter(
          (b): b is { type: 'tool-call'; id?: string; name?: string; arguments?: string } =>
            b.type === 'tool-call',
        )
        .map((b) => ({
          id: b.id ?? '',
          type: 'function' as const,
          function: { name: b.name ?? '', arguments: b.arguments },
        }))
      messages.push({
        role: 'assistant',
        content: text || null,
        ...(reasoning ? { reasoning_content: reasoning } : {}),
        ...(calls.length ? { tool_calls: calls } : {}),
        loss_mask: 1,
      })
    } else if (ev.type === 'tool/result') {
      const msg = data.message as { toolCallId?: string; content?: TraceBlock[] } | undefined
      messages.push({
        role: 'tool',
        tool_call_id: msg?.toolCallId ?? '',
        content: joinText(msg?.content),
        loss_mask: 0,
      })
    }
  }
  if (jsonl.length && !messages.length) throw new Error('DSH trace contains no recognized message events')
  return messages
}

export type TraceValidity = 'valid' | 'malformed-tool-args' | 'incomplete'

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
      if (typeof call.function.arguments !== 'string') {
        malformedArgs = true
      } else {
        try {
          const args: unknown = JSON.parse(call.function.arguments)
          if (!args || typeof args !== 'object' || Array.isArray(args)) malformedArgs = true
        } catch {
          malformedArgs = true
        }
      }
      ids.add(call.id)
      pending.add(call.id)
    }
  }
  if (!assistant || pending.size) return 'incomplete'
  return malformedArgs ? 'malformed-tool-args' : 'valid'
}

export function complete(messages: readonly SftMessage[]): boolean {
  return traceValidity(messages) === 'valid'
}

export function messageIdentity(messages: readonly SftMessage[]) {
  const ids = new Map<string, number>()
  return messages.map((message) => {
    if (message.role === 'tool') return { ...message, tool_call_id: ids.get(message.tool_call_id) }
    if (message.role !== 'assistant' || !message.tool_calls) return message
    return {
      ...message,
      tool_calls: message.tool_calls.map((call) => {
        ids.set(call.id, ids.size)
        const args = call.function.arguments
        const normalized = args === undefined ? undefined : canonicalize(JSON.parse(args))
        return { ...call, id: ids.get(call.id), function: { ...call.function, arguments: normalized } }
      }),
    }
  })
}

function classifyAlignment(rootVerdict: string, node: TaskNode): SpecAlignment {
  if (rootVerdict === 'pass' && node.state === 'passed') {
    return node.revision > 0 ? 'repaired-aligned' : 'aligned'
  }
  if (rootVerdict === 'fail' && node.depth > 0 && node.state === 'passed') {
    return 'local-pass-root-fail'
  }
  return 'failed'
}

export function submittedDelivery(messages: readonly SftMessage[], node: TaskNode): boolean {
  const submits = new Set<string>()
  for (const message of messages) {
    if (message.role === 'assistant') {
      for (const call of message.tool_calls ?? []) {
        if (call.function.name === 'submit') submits.add(call.id)
      }
    }
    if (message.role !== 'tool' || !submits.delete(message.tool_call_id)) continue
    let result: unknown
    try {
      result = JSON.parse(message.content)
    } catch {
      continue
    }
    if (!result || typeof result !== 'object' || !('submitted' in result) || result.submitted !== true) {
      continue
    }
    if (!node.deliveryRef || !('deliveryRef' in result) || result.deliveryRef !== node.deliveryRef) {
      return false
    }
    return node.feedback === 'private'
      ? !('receiptRef' in result)
      : 'receiptRef' in result && result.receiptRef === node.receiptRef
  }
  return false
}

function acceptedDecision(
  role: SessionRole,
  node: TaskNode,
  nodes: ReadonlyMap<string, TaskNode>,
  messages: readonly SftMessage[],
): string | undefined {
  if (role === 'worker-leaf' || role === 'worker-integrate') {
    const expected = node.kind === 'leaf' ? 'worker-leaf' : 'worker-integrate'
    return role === expected && submittedDelivery(messages, node) ? `${role}:${node.id}` : undefined
  }
  const calls = new Map<string, string>()
  for (const message of messages) {
    if (message.role === 'assistant') {
      for (const call of message.tool_calls ?? []) calls.set(call.id, call.function.name)
    }
    if (message.role !== 'tool') continue
    const call = calls.get(message.tool_call_id)
    let result: unknown
    try {
      result = JSON.parse(message.content)
    } catch {
      continue
    }
    if (!result || typeof result !== 'object') continue
    if (role === 'planner-expand') {
      if (call === 'commit_leaf' && 'committed' in result && result.committed === 'leaf' && node.kind === 'leaf') {
        return `${role}:${node.id}`
      }
      if (
        call === 'commit_partition' &&
        node.kind === 'composite' &&
        'proposed' in result &&
        result.proposed === 'partition'
      ) {
        return `${role}:${node.id}`
      }
    } else if (role === 'planner-verifier' && call === 'commit_verifier' && 'committed' in result) {
      const key = result.committed
      const child = node.children.map((id) => nodes.get(id)).find((c) => c?.key === key)
      if (child?.state === 'passed' && child.revision === 0) return `${role}:${child.id}`
    } else if (role === 'planner-repair' && call === 'commit_repair' && 'repaired' in result && 'revision' in result) {
      const key = result.repaired
      const child = node.children.map((id) => nodes.get(id)).find((c) => c?.key === key)
      if (child?.state === 'passed' && child.revision === result.revision) return `${role}:${child.id}`
    }
  }
  return undefined
}

function matchesWorkerStart(
  start: SessionStart | undefined,
  node: TaskNode,
  nodes: ReadonlyMap<string, TaskNode>,
): boolean {
  if (!start) return node.parentId === null
  if (start.revision !== node.revision || start.verifierRef !== node.verifierRef || start.kind !== node.kind) {
    return false
  }
  for (const mount of start.mounts ?? []) {
    const current = nodes.get(mount.id)
    if (
      current?.revision !== mount.revision ||
      current.deliveryRef !== mount.deliveryRef ||
      current.receiptRef !== mount.receiptRef
    ) {
      return false
    }
  }
  return true
}

export function exportRunTrajectories(
  store: Store,
  runId: string,
  options: { eligibleOnly?: boolean } = {},
): ExportedTrajectory[] {
  const run = store.getRun(runId)
  const nodes = new Map(store.listNodes(runId).map((n) => [n.id, n]))
  const root = run.rootNodeId ? nodes.get(run.rootNodeId) : null
  const judged = run.verdict === 'pass' || run.verdict === 'fail'
  if (judged && root?.feedback !== 'public') rootEvidence(store, runId)
  if (run.verdict === 'pass' && root?.feedback === 'private') {
    for (const child of nodes.values()) {
      if (!child.parentId) continue
      if (child.state !== 'passed' || !child.deliveryRef || !child.receiptRef) {
        throw new Error('Missing verified child: ' + child.id)
      }
      const receipt = store.readJson(child.receiptRef, verifierReceipt)
      if (
        !receipt.passed ||
        receipt.exitCode !== 0 ||
        receipt.executionError ||
        receipt.timedOut ||
        receipt.origin !== 'planner-spec' ||
        receipt.candidateRef !== child.deliveryRef ||
        receipt.verifierRef !== child.verifierRef
      ) {
        throw new Error('Invalid child receipt: ' + child.id)
      }
    }
  }
  const sessions = store.listSessions(runId)
  const starts = sessionStarts(store, runId)
  const rows: ExportedTrajectory[] = []
  const attributed = new Set<string>()

  for (const s of sessions.reverse()) {
    const node = nodes.get(s.nodeId)
    if (!node) continue
    const rawTrace = s.traceRef ? store.readBlob(s.traceRef).toString('utf8') : ''
    const messages = parseDshTrace(rawTrace)
    const start = starts.get(s.id)
    const currentWorker = !s.role.startsWith('worker-') || matchesWorkerStart(start, node, nodes)
    const specAlignment = currentWorker ? classifyAlignment(run.verdict, node) : 'superseded'
    const decision =
      root?.feedback === 'private' &&
      currentWorker &&
      complete(messages) &&
      run.verdict === 'pass' &&
      s.outcome === 'completed' &&
      node.state === 'passed'
        ? acceptedDecision(s.role, node, nodes, messages)
        : undefined
    const sftEligible = decision !== undefined && !attributed.has(decision)
    if (decision) attributed.add(decision)

    if (options.eligibleOnly && !sftEligible) continue

    const childRevisions = node.children.reduce((sum, id) => sum + (nodes.get(id)?.revision ?? 0), 0)
    rows.push({
      runId,
      sessionId: s.id,
      nodeId: node.id,
      nodeKey: node.key,
      nodeDepth: node.depth,
      nodeKind: start?.kind ?? null,
      nodeState: start?.state ?? null,
      finalState: node.state,
      finalKind: node.kind,
      revision: start?.revision ?? null,
      finalRevision: node.revision,
      childRevisions,
      sessionStart: start ?? null,
      role: s.role,
      provider: s.provider,
      model: s.model,
      rootVerdict: run.verdict,
      specAlignment,
      sftEligible,
      tools: JSON.parse(s.toolsJson) as unknown[],
      messages,
    })
  }
  return rows.reverse()
}

/** Strip DSH's ToolArgsError wrapper so verifier/mutation tool failures parse consistently. */
export function unwrapToolError(content: unknown): string {
  return typeof content === 'string' ? content.replace(/^Error: invalid arguments:\s*/, '') : ''
}

export function writeSftJsonl(
  store: Store,
  runIds: readonly string[],
  outPath: string,
  options: { eligibleOnly?: boolean } = {},
): { total: number; eligible: number; localPassRootFailSessions: number } {
  const all = runIds.flatMap((id) => exportRunTrajectories(store, id, options))
  const content = all.map((r) => JSON.stringify(r)).join('\n') + (all.length ? '\n' : '')
  writeFileSync(outPath, content, 'utf8')
  return {
    total: all.length,
    eligible: all.filter((r) => r.sftEligible).length,
    localPassRootFailSessions: all.filter((r) => r.specAlignment === 'local-pass-root-fail').length,
  }
}

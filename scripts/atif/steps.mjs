import { classifySubmitResult } from '../../src/trace.ts'
/** @import { ParsedTrace, TraceUsage } from '../../src/trace.ts' */
/** @import { AtifStep, AtifToolCall, AtifMetrics } from './schema.mjs' */

/**
 * @param {string | null} rawError @param {boolean} isPrivate
 * @param {boolean} redactPrivate @param {Record<string, unknown> | null} rawRootReceipt
 */
export function sanitizeError(rawError, isPrivate, redactPrivate, rawRootReceipt) {
  if (!rawError || !redactPrivate || !isPrivate) return rawError
  const secrets = [rawRootReceipt?.executionError, rawRootReceipt?.stdout, rawRootReceipt?.stderr]
    .filter((v) => typeof v === 'string' && v.length > 0)
  return /verifier|oracle|receipt/i.test(rawError) || secrets.some((s) => rawError.includes(/** @type {string} */ (s)))
    ? '[REDACTED: private root oracle error]'
    : rawError
}

/** @param {readonly Record<string, unknown>[]} work200 @param {{ time?: number; usage?: TraceUsage }[]} assistantEvents */
function pairRequests(work200, assistantEvents) {
  /** @type {(Record<string, unknown> | null)[]} */
  const paired = []
  let cursor = 0
  for (let i = 0; i < assistantEvents.length; i++) {
    const { usage, time } = assistantEvents[i]
    const evTotal = usage
      ? (usage.totalTokens ?? (usage.inputTokens ?? 0) + (usage.cacheReadTokens ?? 0) + (usage.cacheWriteTokens ?? 0) + (usage.outputTokens ?? 0))
      : null
    const evTime = typeof time === 'number' ? time : null
    const remaining = assistantEvents.length - i
    let matched = -1
    for (let j = cursor; j < work200.length; j++) {
      const req = work200[j]
      const timeOk = evTime === null || typeof req.started !== 'number' || req.started <= evTime + 5000
      if (timeOk && ((evTotal !== null && req.totalTokens === evTotal) || (evTotal === null && work200.length - j === remaining))) {
        matched = j
        break
      }
    }
    if (matched < 0 && cursor < work200.length && work200.length - cursor === remaining && (work200[cursor].totalTokens === null || evTotal === null)) {
      matched = cursor
    }
    paired.push(matched >= 0 ? work200[matched] : null)
    if (matched >= 0) cursor = matched + 1
  }
  return paired
}

/** @param {Record<string, unknown>} req */
function summarizeRequestRow(req) {
  return {
    id: req.id, purpose: req.purpose, status: req.status ?? null, reserved_tokens: req.reservedTokens,
    ...(typeof req.totalTokens === 'number' ? { total_tokens: req.totalTokens } : {}),
    ...(req.gatewayId ? { gateway_id: req.gatewayId } : {}),
    started: req.started, ended: req.ended ?? null,
    ...(typeof req.ended === 'number' && typeof req.started === 'number' ? { latency_ms: Math.max(0, req.ended - req.started) } : {}),
    ...(req.error ? { error: req.error } : {}),
  }
}

/**
 * @param {TraceUsage | undefined} usage @param {Record<string, unknown> | null} pairedReq
 * @param {Record<string, unknown>[]} httpRetries @param {Record<string, unknown>[]} traceRetries
 * @returns {AtifMetrics | undefined}
 */
function buildStepMetrics(usage, pairedReq, httpRetries, traceRetries) {
  if (!usage && !pairedReq) return undefined
  /** @type {Record<string, unknown>} */
  const extra = {}
  if (pairedReq) {
    extra.reserved_tokens = pairedReq.reservedTokens
    extra.request_id = pairedReq.id
    if (pairedReq.gatewayId) extra.gateway_id = pairedReq.gatewayId
    if (typeof pairedReq.ended === 'number' && typeof pairedReq.started === 'number') extra.latency_ms = Math.max(0, pairedReq.ended - pairedReq.started)
    if (pairedReq.error) extra.error = pairedReq.error
  }
  if (httpRetries.length) extra.http_retries = httpRetries
  if (traceRetries.length) extra.trace_retries = traceRetries
  if (!usage) return Object.keys(extra).length ? { extra } : undefined
  const cached = usage.cacheReadTokens ?? 0
  const cacheWrite = usage.cacheWriteTokens ?? 0
  const prompt = (usage.inputTokens ?? 0) + cached + cacheWrite
  const completion = usage.outputTokens ?? 0
  extra.total_tokens = usage.totalTokens ?? prompt + completion
  extra.input_tokens_uncached = usage.inputTokens ?? 0
  if (cacheWrite > 0) extra.cache_write_tokens = cacheWrite
  return { prompt_tokens: prompt, completion_tokens: completion, cached_tokens: cached, extra }
}

/**
 * @param {any} session @param {any} node @param {any} config
 * @param {readonly Record<string, unknown>[]} requests @param {ParsedTrace} trace
 * @param {boolean} redactPrivate @param {Record<string, unknown> | null} rawRootReceipt
 */
export function buildSessionSteps(session, node, config, requests, trace, redactPrivate, rawRootReceipt) {
  if (!trace.events.length) return null

  const assistantEvents = trace.events.filter((ev) => ev.kind === 'assistant')
  const work200 = requests.filter((r) => r.purpose === 'work' && r.status === 200)
  const retryRows = requests.filter((r) => r.purpose === 'work' && r.status !== 200)
  const compactionRows = requests.filter((r) => r.purpose !== 'work')
  const pairedReqs = pairRequests(work200, assistantEvents)

  const defaultSpec = session.role === 'research'
    ? (config.models.research ?? config.models.planner)
    : session.role.startsWith('planner-') ? config.models.planner : config.models.worker
  const headerModel = trace.header.model ?? session.model
  const headerEffort = trace.header.reasoningEffort ?? defaultSpec.effort

  let lastTs = typeof session.started === 'number' ? session.started : Date.now()
  let assistantCursor = 0
  let prevReqStarted = -Infinity
  /** @type {AtifStep[]} */
  const steps = []
  /** @type {Map<string, { step: AtifStep; callName: string; callArgs: Record<string, unknown>; malformed: boolean }>} */
  const callIndex = new Map()
  const seenResults = new Set()
  /** @type {{ step: AtifStep; toolCallId: string; kind: string; childKey?: string; targetRevision?: number; time: number }[]} */
  const toolEvents = []

  const nextTimestamp = (/** @type {number | undefined} */ rawTime) => {
    lastTs = typeof rawTime === 'number' && Number.isFinite(rawTime) ? rawTime : lastTs + 1
    return new Date(lastTs).toISOString()
  }

  for (const ev of trace.events) {
    if (ev.kind === 'system' || ev.kind === 'user') {
      steps.push({ step_id: steps.length + 1, timestamp: nextTimestamp(ev.time), source: ev.kind, message: ev.text })
      continue
    }
    if (ev.kind === 'assistant') {
      const pairedReq = pairedReqs[assistantCursor++] ?? null
      const stepNum = steps.length + 1
      /** @type {AtifToolCall[]} */
      const toolCalls = ev.toolCalls.map((call, pos) => ({
        tool_call_id: call.id || `call-${String(stepNum)}-${String(pos)}`,
        function_name: call.name || '_unknown',
        arguments: call.args,
        ...(call.malformed ? { extra: { malformed_tool_args: true } } : {}),
      }))
      const bound = typeof pairedReq?.started === 'number' ? pairedReq.started : (ev.time ?? Infinity)
      const stepRetries = retryRows.filter((r) => typeof r.started === 'number' && r.started > prevReqStarted && r.started <= bound).map(summarizeRequestRow)
      if (typeof pairedReq?.started === 'number') prevReqStarted = pairedReq.started
      else if (ev.time !== undefined) prevReqStarted = ev.time

      const hasErrorOnly = Boolean(ev.error) && !ev.usage && !pairedReq && !ev.text && !ev.reasoning && !toolCalls.length
      const llmCallCount = hasErrorOnly ? 0 : 1
      const metrics = llmCallCount > 0 ? buildStepMetrics(ev.usage, pairedReq, stepRetries, ev.retries) : undefined
      const modelName = ev.model ?? headerModel
      const errMsg = ev.error && typeof ev.error === 'object' && 'message' in ev.error ? String(ev.error.message ?? '') : ''
      /** @type {AtifStep} */
      const step = {
        step_id: stepNum, timestamp: nextTimestamp(ev.time), source: 'agent',
        ...(modelName ? { model_name: modelName } : {}),
        ...(headerEffort ? { reasoning_effort: headerEffort } : {}),
        message: hasErrorOnly ? errMsg : ev.text,
        ...(llmCallCount > 0 && ev.reasoning ? { reasoning_content: ev.reasoning } : {}),
        ...(toolCalls.length ? { tool_calls: toolCalls } : {}),
        ...(metrics ? { metrics } : {}),
        llm_call_count: llmCallCount,
        ...(ev.error !== undefined ? { extra: { llm_error: ev.error } } : {}),
      }
      steps.push(step)
      for (const tc of toolCalls) {
        callIndex.set(tc.tool_call_id, { step, callName: tc.function_name, callArgs: tc.arguments, malformed: Boolean(tc.extra?.malformed_tool_args) })
      }
      continue
    }

    const entry = callIndex.get(ev.toolCallId)
    if (!entry) continue
    seenResults.add(ev.toolCallId)

    let contentText = ev.rawContent
    const isPrivateSubmit = redactPrivate && node.feedback === 'private' && (entry.callName === 'submit' || entry.callName === 'run_verifier')
    if (isPrivateSubmit && ev.parsedJson && ('stdout' in ev.parsedJson || 'stderr' in ev.parsedJson || 'executionError' in ev.parsedJson || 'receiptRef' in ev.parsedJson)) {
      const sanitized = { ...ev.parsedJson }
      delete sanitized.stdout; delete sanitized.stderr; delete sanitized.executionError; delete sanitized.receiptRef
      contentText = JSON.stringify(sanitized)
    } else if (isPrivateSubmit && ev.isError && !ev.parsedJson) {
      contentText = sanitizeError(ev.rawContent, true, redactPrivate, rawRootReceipt) ?? ''
    }

    const targetStep = entry.step
    ;(targetStep.observation ??= { results: [] }).results.push({ source_call_id: ev.toolCallId, content: contentText })
    const stepExtra = (targetStep.extra ??= {})
    if (ev.isError) {
      const msgText = isPrivateSubmit ? sanitizeError(ev.unwrappedError, true, redactPrivate, rawRootReceipt) : ev.unwrappedError
      if (msgText) stepExtra.unwrapped_tool_error = typeof stepExtra.unwrapped_tool_error === 'string' ? `${stepExtra.unwrapped_tool_error}\n${msgText}` : msgText
    }

    const res = trace.toolResults.get(ev.toolCallId)
    const evTime = ev.time ?? Date.parse(targetStep.timestamp)
    if (res?.submitOutcome?.mutation) stepExtra.mutation = { ...res.submitOutcome.mutation }
    if (res?.escalationOutcome) {
      const esc = res.escalationOutcome
      stepExtra.escalation = { kind: esc.kind, accepted: esc.accepted, args: esc.args, ...(esc.result ? { result: esc.result } : {}) }
      if (esc.accepted) {
        const childKey = esc.kind === 'reopen_child' ? (esc.childKey ?? '') : esc.kind === 'reopen_upstream' ? (esc.upstreamKey ?? '') : node.key
        toolEvents.push({ step: targetStep, toolCallId: ev.toolCallId, kind: esc.kind, childKey, time: evTime })
      }
    }
    if (res?.repairOutcome) {
      const rep = res.repairOutcome
      stepExtra.repair = { accepted: rep.accepted, childKey: rep.childKey ?? null, revision: rep.revision ?? null, args: rep.args, ...(rep.result ? { result: rep.result } : {}) }
      if (rep.accepted && rep.childKey) {
        toolEvents.push({ step: targetStep, toolCallId: ev.toolCallId, kind: 'commit_repair', childKey: rep.childKey, targetRevision: rep.revision, time: evTime })
      }
    }
    if (res?.plannerDecision?.accepted && (res.plannerDecision.kind === 'commit_leaf' || res.plannerDecision.kind === 'commit_partition')) {
      toolEvents.push({ step: targetStep, toolCallId: ev.toolCallId, kind: res.plannerDecision.kind, time: evTime })
    }
    if (!Object.keys(stepExtra).length) delete targetStep.extra
  }

  for (const [callId, entry] of callIndex) {
    if (seenResults.has(callId) || entry.callName !== 'submit') continue
    if (entry.step.extra?.mutation !== undefined) continue
    const outcome = classifySubmitResult(entry.callArgs, entry.malformed, null, false)
    if (outcome.mutation) entry.step.extra = { ...(entry.step.extra ?? {}), mutation: { ...outcome.mutation } }
  }

  return steps.length
    ? { steps, toolEvents, httpRetries: retryRows.map(summarizeRequestRow), compactionRequests: compactionRows.map(summarizeRequestRow) }
    : null
}

/** @param {AtifStep[]} steps */
export function summarizeStepMetrics(steps) {
  let promptTokens = 0, completionTokens = 0, cachedTokens = 0, llmCalls = 0
  for (const step of steps) {
    if (step.source === 'agent' && (step.llm_call_count ?? 0) > 0) llmCalls += step.llm_call_count ?? 1
    if (step.metrics) {
      promptTokens += step.metrics.prompt_tokens ?? 0
      completionTokens += step.metrics.completion_tokens ?? 0
      cachedTokens += step.metrics.cached_tokens ?? 0
    }
  }
  return { promptTokens, completionTokens, cachedTokens, llmCalls }
}

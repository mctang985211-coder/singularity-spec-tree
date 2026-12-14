import { readFileSync } from 'node:fs'
import { contribution, partitionFeedback } from '../../src/contribution.ts'
import { hasPrivateOracle } from '../../src/evidence.ts'
import { exportRunTrajectories } from '../../src/export.ts'
import { sessionStarts } from '../../src/provenance.ts'
import { runConfig, verifierReceipt } from '../../src/schema.ts'
import { readRunTraces } from '../../src/trace.ts'
import { linkSessions, parseRepairTarget, parseVerifierChildKey } from './links.mjs'
import { validateAtifTrajectory } from './schema.mjs'
import { buildSessionSteps, sanitizeError, summarizeStepMetrics } from './steps.mjs'
/** @import { AtifTrajectory } from './schema.mjs' */
/** @import { Store } from '../../src/store.ts' */

const PACKAGE_VERSION = /** @type {{ version?: string }} */ (
  JSON.parse(readFileSync(new URL('../../package.json', import.meta.url), 'utf8'))
).version ?? '0.1.0'

/** @param {unknown} raw */
function normalizeToolDefinition(raw) {
  const obj = raw && typeof raw === 'object' ? /** @type {Record<string, unknown>} */ (raw) : {}
  if (obj.type === 'function' && obj.function && typeof obj.function === 'object') return obj
  return {
    type: 'function',
    function: {
      name: typeof obj.name === 'string' ? obj.name : '',
      description: typeof obj.description === 'string' ? obj.description : '',
      parameters: obj.parameters && typeof obj.parameters === 'object' ? obj.parameters : { type: 'object', properties: {} },
    },
  }
}

/** @param {unknown} ablation @param {boolean} redactPrivate */
function sanitizeAblation(ablation, redactPrivate) {
  if (!ablation || typeof ablation !== 'object') return ablation
  const cloned = /** @type {any} */ (JSON.parse(JSON.stringify(ablation)))
  if (!redactPrivate || Array.isArray(cloned)) return cloned
  const scrub = (e) => { if (e && typeof e === 'object' && e.executionError) e.executionError = '[REDACTED]' }
  scrub(cloned.baseline)
  if (Array.isArray(cloned.results)) for (const item of cloned.results) scrub(item)
  return cloned
}

/** @param {unknown} ablation @param {{ id: string; key: string }} node */
function findNodeAblation(ablation, node) {
  if (!ablation || typeof ablation !== 'object') return undefined
  const list = Array.isArray(ablation) ? ablation : Array.isArray(/** @type {any} */ (ablation).results) ? /** @type {any} */ (ablation).results : []
  return list.find((item) => item && typeof item === 'object' && (item.nodeId === node.id || (!item.nodeId && item.key === node.key)))
}

/** @param {{ nodeId: string }} s @param {{ id: string; name: string; verdict: string; error: string | null }} run */
function researchNodeStub(s, run) {
  return /** @type {any} */ ({
    id: s.nodeId, runId: run.id, parentId: null, depth: 0, key: 'research', goal: run.name,
    outputs: [], dependsOn: [], inputsRef: '', interfaceRef: null, verifier: null, verifierRef: null,
    verifierOrigin: 'planner-spec', feedback: 'public', kind: null,
    state: run.verdict === 'completed' ? 'passed' : 'failed', revision: 0, children: [],
    rationale: null, discoveredFacts: [], deliveryRef: null, receiptRef: null, handoffNote: null, error: run.error,
  })
}

const metricSummaryBlock = (m, steps) => ({
  total_steps: steps,
  total_prompt_tokens: m.promptTokens,
  total_completion_tokens: m.completionTokens,
  total_cached_tokens: m.cachedTokens,
  total_tokens: m.promptTokens + m.completionTokens,
  llm_calls: m.llmCalls,
})

/**
 * Build a lossless, strictly validated ATIF-v1.7 Trajectory for a Spec-Tree run.
 * @param {Store} store @param {string} runId
 * @param {{ ablation?: Record<string, unknown> | unknown[]; redactPrivate?: boolean }} [options]
 * @returns {AtifTrajectory}
 */
export function buildAtifTrajectory(store, runId, options = {}) {
  const redactPrivate = options.redactPrivate ?? true
  const run = store.getRun(runId)
  const config = store.readJson(run.configRef, runConfig)
  const nodes = [...store.listNodes(runId)]
  const nodeById = new Map(nodes.map((n) => [n.id, n]))
  const rawSessions = [...store.listSessions(runId)]
  const starts = sessionStarts(store, runId)
  const traces = readRunTraces(store, runId)
  const exportBySession = new Map(exportRunTrajectories(store, runId, { traces }).map((row) => [row.sessionId, row]))
  const contributions = contribution(store, nodes, traces)
  const contributionByNode = new Map(contributions.map((c) => [c.nodeId, c]))
  const sessionUsageRows = store.sessionUsage(runId)
  const usageBySession = new Map(sessionUsageRows.map((row) => [row.id, row]))
  const partitions = partitionFeedback(nodes, sessionUsageRows)
  const partitionByNode = new Map(partitions.map((p) => [p.nodeId, p]))
  const runUsage = store.runUsage(runId)

  const allRequests = /** @type {Record<string, unknown>[]} */ (
    store.db.prepare('SELECT * FROM requests WHERE runId=? ORDER BY started ASC, rowid ASC').all(runId)
  )
  const requestsBySession = Map.groupBy(allRequests, (req) => String(req.sessionId))

  const rootNode = run.rootNodeId
    ? nodeById.get(run.rootNodeId) ?? null
    : nodes.find((n) => n.parentId === null && n.depth === 0) ?? null
  const rawRootReceipt = rootNode?.receiptRef ? store.readJson(rootNode.receiptRef, verifierReceipt) : null
  const sanitizedAblation = options.ablation !== undefined ? sanitizeAblation(options.ablation, redactPrivate) : undefined

  const builtSessions = []
  const omittedSessions = []
  const omit = (s, reason) => omittedSessions.push({ sessionId: s.id, nodeId: s.nodeId, role: s.role, outcome: s.outcome, reason })
  for (const s of rawSessions) {
    const node = nodeById.get(s.nodeId) ?? (s.role === 'research' ? researchNodeStub(s, run) : undefined)
    if (!node) { omit(s, 'missing-node'); continue }
    const trace = traces.get(s.id)
    if (!trace?.events.length) { omit(s, s.traceRef ? 'no-step-events' : 'empty-trace'); continue }
    const parsed = buildSessionSteps(s, node, config, requestsBySession.get(s.id) ?? [], trace, redactPrivate, rawRootReceipt)
    if (!parsed) { omit(s, 'no-step-events'); continue }
    const start = starts.get(s.id) ?? null
    builtSessions.push({
      session: s, node, trace, parsed, exportRow: exportBySession.get(s.id) ?? null, start,
      repairTarget: s.role === 'planner-repair' ? start?.target ?? parseRepairTarget(s.assignment) : null,
      verifierChildKey: s.role === 'planner-verifier' ? start?.target?.childKey ?? parseVerifierChildKey(s.assignment) : null,
    })
  }
  if (!builtSessions.length) throw new Error(`Run ${runId} has no trace steps to export as ATIF`)

  const rootEntry =
    (rootNode && (builtSessions.find((b) => b.node.id === rootNode.id && b.session.role === 'planner-expand') ??
      builtSessions.find((b) => b.node.id === rootNode.id && b.session.role === 'worker-leaf') ??
      builtSessions.find((b) => b.node.id === rootNode.id))) ??
    builtSessions[0]

  const { subagentEntries, unlinkedSubagents } = linkSessions(builtSessions, rootEntry, nodes, run.id)

  /** @param {typeof builtSessions[number]} entry @returns {AtifTrajectory} */
  const toTrajectory = (entry) => {
    const { session, node, trace, parsed, exportRow, start } = entry
    const isPrivate = node.feedback === 'private'
    const rawTools = JSON.parse(session.toolsJson)
    const toolDefs = Array.isArray(rawTools) ? rawTools.map(normalizeToolDefinition) : []
    const stepSummary = summarizeStepMetrics(parsed.steps)
    const sessionUsage = usageBySession.get(session.id)
    const childRevisions = exportRow?.childRevisions ?? node.children.reduce((sum, id) => sum + (nodeById.get(id)?.revision ?? 0), 0)
    const cleanErr = (msg) => sanitizeError(msg, isPrivate, redactPrivate, rawRootReceipt)
    const nodeAblation = findNodeAblation(sanitizedAblation, node)

    return {
      schema_version: 'ATIF-v1.7', session_id: run.id, trajectory_id: session.id,
      agent: {
        name: 'spec-tree', version: PACKAGE_VERSION, model_name: session.model,
        ...(toolDefs.length ? { tool_definitions: toolDefs } : {}),
        extra: { role: session.role, provider: session.provider, node_id: node.id, node_key: node.key, node_depth: node.depth },
      },
      steps: parsed.steps,
      final_metrics: {
        total_prompt_tokens: stepSummary.promptTokens, total_completion_tokens: stepSummary.completionTokens,
        total_cached_tokens: stepSummary.cachedTokens, total_steps: parsed.steps.length,
        extra: {
          total_tokens: stepSummary.promptTokens + stepSummary.completionTokens,
          llm_calls: stepSummary.llmCalls,
          requests: sessionUsage?.requests ?? (requestsBySession.get(session.id)?.length ?? 0),
          known_tokens: sessionUsage?.knownTokens ?? 0,
          unknown_requests: sessionUsage?.unknownRequests ?? 0,
          committed_tokens: sessionUsage?.committedTokens ?? 0,
          http_retry_count: parsed.httpRetries.length,
          compaction_request_count: parsed.compactionRequests.length,
        },
      },
      extra: {
        spec_tree: {
          runId: run.id, sessionId: session.id, nodeId: node.id, nodeKey: node.key, nodeDepth: node.depth, role: session.role,
          nodeKind: exportRow?.nodeKind ?? start?.kind ?? null, nodeState: exportRow?.nodeState ?? start?.state ?? null,
          finalKind: node.kind, finalState: node.state,
          revision: exportRow?.revision ?? start?.revision ?? null, finalRevision: node.revision, childRevisions,
          rootVerdict: run.verdict,
          specAlignment: exportRow?.specAlignment ?? (node.state === 'passed' && run.verdict === 'pass' ? 'aligned' : 'failed'),
          sftEligible: exportRow?.sftEligible ?? false,
          traceValidity: trace.validity, sessionStart: start, mounts: start?.mounts ?? [], outcome: session.outcome,
          error: cleanErr(session.error),
          ...(node.error ? { nodeError: cleanErr(node.error) } : {}),
          ...(node.partitionFallback ? { partitionFallback: node.partitionFallback } : {}),
          ...(entry.verifierChildKey ? { verifierChildKey: entry.verifierChildKey } : {}),
          ...(entry.repairTarget ? { repairTarget: entry.repairTarget } : {}),
          ...(parsed.httpRetries.length ? { http_retries: parsed.httpRetries } : {}),
          ...(parsed.compactionRequests.length ? { compaction_requests: parsed.compactionRequests } : {}),
        },
        ...(contributionByNode.has(node.id) ? { contribution: contributionByNode.get(node.id) } : {}),
        ...(partitionByNode.has(node.id) ? { partition: partitionByNode.get(node.id) } : {}),
        ...(nodeAblation !== undefined ? { ablation: nodeAblation } : {}),
      },
    }
  }

  const rootTrajectory = toTrajectory(rootEntry)
  const subagentTrajectories = subagentEntries.map(toTrajectory)
  const rootOnly = summarizeStepMetrics(rootTrajectory.steps)
  const treeTotals = subagentTrajectories.reduce(
    (acc, sub) => {
      const m = sub.final_metrics
      const ex = /** @type {Record<string, unknown> | undefined} */ (m?.extra)
      acc.promptTokens += m?.total_prompt_tokens ?? 0
      acc.completionTokens += m?.total_completion_tokens ?? 0
      acc.cachedTokens += m?.total_cached_tokens ?? 0
      acc.steps += sub.steps.length
      acc.llmCalls += Number(ex?.llm_calls ?? 0)
      acc.httpRetries += Number(ex?.http_retry_count ?? 0)
      acc.compactionReqs += Number(ex?.compaction_request_count ?? 0)
      return acc
    },
    { ...rootOnly, steps: rootTrajectory.steps.length, httpRetries: rootEntry.parsed.httpRetries.length, compactionReqs: rootEntry.parsed.compactionRequests.length },
  )
  const compactionTokens = allRequests.filter((r) => r.purpose !== 'work').reduce((s, r) => s + (typeof r.totalTokens === 'number' ? r.totalTokens : 0), 0)

  rootTrajectory.final_metrics = {
    total_prompt_tokens: treeTotals.promptTokens,
    total_completion_tokens: treeTotals.completionTokens,
    total_cached_tokens: treeTotals.cachedTokens,
    total_steps: treeTotals.steps,
    extra: {
      root_only: metricSummaryBlock(rootOnly, rootTrajectory.steps.length),
      tree_total: { ...metricSummaryBlock(treeTotals, treeTotals.steps), subagent_count: subagentTrajectories.length },
      store_run_usage: runUsage,
      http_retry_count: treeTotals.httpRetries,
      compaction_request_count: treeTotals.compactionReqs,
      compaction_tokens: compactionTokens,
    },
  }
  if (subagentTrajectories.length) {
    rootTrajectory.notes =
      `final_metrics aggregates across the root trajectory (${String(rootTrajectory.steps.length)} steps) ` +
      `and ${String(subagentTrajectories.length)} subagent trajectories (${String(treeTotals.steps)} total_steps across the Spec-Tree). ` +
      `See final_metrics.extra.root_only and final_metrics.extra.tree_total for the split.`
  }

  const rootSpecTree = /** @type {Record<string, unknown>} */ (rootTrajectory.extra?.spec_tree)
  if (run.error) rootSpecTree.runError = sanitizeError(run.error, rootNode?.feedback === 'private', redactPrivate, rawRootReceipt)
  if (rootNode) rootSpecTree.independentRoot = hasPrivateOracle(rootNode) && ['pass', 'fail'].includes(run.verdict)
  if (rawRootReceipt) {
    rootSpecTree.rootReceipt = redactPrivate
      ? {
          passed: rawRootReceipt.passed, timedOut: rawRootReceipt.timedOut,
          ...(rawRootReceipt.reward !== undefined ? { reward: rawRootReceipt.reward } : {}),
          ...(rawRootReceipt.metrics !== undefined ? { metrics: rawRootReceipt.metrics } : {}),
          redacted: true,
        }
      : rawRootReceipt
  }
  if (!redactPrivate && rootNode) rootSpecTree.rootVerifier = rootNode.verifier
  if (omittedSessions.length) rootSpecTree.omittedSessions = omittedSessions
  if (rootTrajectory.extra) {
    Object.assign(rootTrajectory.extra, {
      contributions,
      partitions,
      ...(sanitizedAblation !== undefined ? { ablation: sanitizedAblation } : {}),
      ...(unlinkedSubagents.length ? { unlinked_subagents: unlinkedSubagents } : {}),
    })
  }
  if (subagentTrajectories.length) rootTrajectory.subagent_trajectories = subagentTrajectories
  return validateAtifTrajectory(rootTrajectory)
}

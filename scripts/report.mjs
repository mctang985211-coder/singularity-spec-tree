import { existsSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { isDeepStrictEqual } from 'node:util'
import { exportRunTrajectories, unwrapToolError } from '../src/export.ts'
import { Store } from '../src/store.ts'
import { verifyDelivery } from '../src/verifier.ts'
import { failureKind, fingerprint, rootEvidence } from './evidence.mjs'
import { publish, schedule } from './paired.mjs'

/**
 * Compute Milestone A verification/recovery metrics from recorded session traces.
 * @param {readonly { nodeId: string; messages: readonly any[] }[]} rows
 * @param {string} rootNodeId
 * @param {string} verdict
 */
export function extractMetrics(rows, rootNodeId, verdict) {
  let mutationChecks = 0
  let mutationAccepted = 0
  let dualReplayRepairs = 0
  let specConflicts = 0
  let reopenChild = 0
  let reopenUpstream = 0
  let requestSplit = 0
  let rootRejects = 0
  for (const row of rows) {
    const calls = new Map()
    for (const msg of row.messages) {
      if (msg.role === 'assistant') {
        for (const call of msg.tool_calls ?? []) {
          const name = call.function?.name
          calls.set(call.id, name)
          if (name === 'report_spec_conflict') specConflicts++
          else if (name === 'reopen_child') reopenChild++
          else if (name === 'reopen_upstream') reopenUpstream++
          else if (name === 'request_split') requestSplit++
        }
        continue
      }
      if (msg.role !== 'tool') continue
      const name = calls.get(msg.tool_call_id)
      if (name === 'submit' && unwrapToolError(msg.content).startsWith('Verifier accepted the mutation')) {
        mutationChecks++
        mutationAccepted++
        continue
      }
      let parsed
      try {
        parsed = JSON.parse(msg.content)
      } catch {
        continue
      }
      if (!parsed || typeof parsed !== 'object') continue
      if (name === 'submit') {
        if (row.nodeId === rootNodeId && parsed.submitted === false && parsed.passed === false) {
          rootRejects++
        }
        if (row.nodeId !== rootNodeId && 'mutation' in parsed && parsed.mutation) {
          mutationChecks++
        }
      } else if (name === 'commit_repair' && 'mutationReplayRef' in parsed) {
        dualReplayRepairs++
      }
    }
  }
  const mutationRejected = Math.max(0, mutationChecks - mutationAccepted)
  const rootRecoveries = rootRejects > 0 && verdict === 'pass' ? 1 : 0
  return {
    mutationChecks,
    mutationAccepted,
    mutationRejected,
    dualReplayRepairs,
    specConflicts,
    reopenChild,
    reopenUpstream,
    requestSplit,
    rootRejects,
    rootRecoveries,
  }
}

/**
 * Summarize paired Spec-Tree vs leaf-only outcomes per round and task family.
 * @param {readonly { family: string; round: number; mode: string; runId?: string; verdict: string; elapsedMs: number; root?: string | null; usage: { knownTokens: number; unknownRequests: number }; metrics?: ReturnType<typeof extractMetrics> }[]} arms
 */
export function summarize(arms) {
  const pairs = []
  for (let i = 0; i < arms.length; i += 2) {
    const group = arms.slice(i, i + 2)
    const tree = group.find((a) => a.mode === 'spec-tree')
    const leaf = group.find((a) => a.mode === 'leaf-only')
    if (!tree || !leaf || tree.family !== leaf.family || tree.round !== leaf.round) {
      throw new Error('Unmatched arms')
    }
    const delta = Number(tree.verdict === 'pass') - Number(leaf.verdict === 'pass')
    const measured = !tree.usage.unknownRequests && !leaf.usage.unknownRequests
    pairs.push({
      family: tree.family,
      round: tree.round,
      first: group[0].mode,
      tree: tree.runId ?? '',
      leaf: leaf.runId ?? '',
      treeVerdict: tree.verdict,
      leafVerdict: leaf.verdict,
      passDelta: delta,
      tokenDelta: measured ? tree.usage.knownTokens - leaf.usage.knownTokens : null,
      elapsedDeltaMs: tree.elapsedMs - leaf.elapsedMs,
      decomposed: tree.root === 'composite',
      mutationChecks: tree.metrics?.mutationChecks ?? 0,
      mutationAccepted: tree.metrics?.mutationAccepted ?? 0,
      dualReplayRepairs: tree.metrics?.dualReplayRepairs ?? 0,
      treeRootRejects: tree.metrics?.rootRejects ?? 0,
      treeRootRecoveries: tree.metrics?.rootRecoveries ?? 0,
      leafRootRejects: leaf.metrics?.rootRejects ?? 0,
      leafRootRecoveries: leaf.metrics?.rootRecoveries ?? 0,
    })
  }
  const families = Array.from(Map.groupBy(pairs, (pair) => pair.family), ([family, trials]) => ({
    family,
    pairs: trials.length,
    decompositions: trials.filter((p) => p.decomposed).length,
    passRateDelta: trials.reduce((sum, p) => sum + p.passDelta, 0) / trials.length,
    mutationChecks: trials.reduce((sum, p) => sum + p.mutationChecks, 0),
    mutationAccepted: trials.reduce((sum, p) => sum + p.mutationAccepted, 0),
    dualReplayRepairs: trials.reduce((sum, p) => sum + p.dualReplayRepairs, 0),
    rootRejects: trials.reduce((sum, p) => sum + p.treeRootRejects + p.leafRootRejects, 0),
    rootRecoveries: trials.reduce((sum, p) => sum + p.treeRootRecoveries + p.leafRootRecoveries, 0),
  }))
  const mutationChecks = pairs.reduce((sum, p) => sum + p.mutationChecks, 0)
  const mutationAccepted = pairs.reduce((sum, p) => sum + p.mutationAccepted, 0)
  const rootRejects = pairs.reduce((sum, p) => sum + p.treeRootRejects + p.leafRootRejects, 0)
  const rootRecoveries = pairs.reduce((sum, p) => sum + p.treeRootRecoveries + p.leafRootRecoveries, 0)
  return {
    pairs,
    families,
    wins: pairs.filter((p) => p.passDelta > 0).length,
    losses: pairs.filter((p) => p.passDelta < 0).length,
    ties: pairs.filter((p) => !p.passDelta).length,
    mutationChecks,
    mutationAccepted,
    mutationCatchRate: mutationChecks ? (mutationChecks - mutationAccepted) / mutationChecks : null,
    dualReplayRepairs: pairs.reduce((sum, p) => sum + p.dualReplayRepairs, 0),
    rootRejects,
    rootRecoveries,
    rootRecoveryRate: rootRejects ? rootRecoveries / rootRejects : null,
  }
}

/** @param {Store} store @param {any} task @param {any} arm */
async function audit(store, task, arm) {
  const { runId, mode, round, family } = arm
  const { spec } = task
  const run = store.getRun(runId)
  if (!run.rootNodeId || run.ended === null) throw new Error('Incomplete run: ' + runId)
  const root = store.getNode(run.rootNodeId)
  const config = { ...spec.config, maxDepth: mode === 'leaf-only' ? 0 : spec.config.maxDepth }
  if (
    run.name !== spec.name + ':' + mode ||
    run.verdict !== arm.verdict ||
    run.configRef !== fingerprint(config) ||
    run.methodRef !== fingerprint(spec.method) ||
    root.inputsRef !== task.inputsRef ||
    root.verifierRef !== task.verifierRef ||
    root.goal !== spec.goal ||
    !isDeepStrictEqual(root.outputs, spec.outputs) ||
    !isDeepStrictEqual(root.verifier.command, spec.verifier.command) ||
    root.verifier.timeoutMs !== spec.verifier.timeoutMs
  ) {
    throw new Error('Snapshot mismatch: ' + runId)
  }
  store.readBlob(run.configRef)
  store.readBlob(run.methodRef)
  const sessions = store.listSessions(runId)
  const requests = /** @type {{ status: number | null; error: string | null; requestRef: string; sessionId: string }[]} */ (
    store.db.prepare('SELECT status, error, requestRef, sessionId FROM requests WHERE runId=? ORDER BY started').all(runId)
  )
  for (const request of requests) {
    const session = sessions.find((s) => s.id === request.sessionId)
    if (!session) throw new Error('Request with missing session: ' + runId)
    const role = session.role.startsWith('planner-') ? 'planner' : 'worker'
    const expected = config.models[role]
    const body = /** @type {{ model?: unknown; reasoning_effort?: unknown }} */ (store.getJson(request.requestRef))
    if (
      session.provider !== expected.provider ||
      session.model !== expected.model ||
      body.model !== expected.model ||
      body.reasoning_effort !== expected.effort
    ) {
      throw new Error('Model or effort drift: ' + request.requestRef)
    }
    if (
      ['planner-expand', 'worker-leaf', 'worker-integrate'].includes(session.role) &&
      !session.assignment.includes(spec.method[role].trim())
    ) {
      throw new Error('Missing Method: ' + session.id)
    }
  }
  const usage = { ...store.runUsage(runId) }
  if (!isDeepStrictEqual(arm.usage, usage)) throw new Error('Usage changed: ' + runId)
  const base = {
    runId,
    family,
    round,
    mode,
    verdict: run.verdict,
    usage,
    statuses: requests.map((r) => r.status),
    elapsedMs: run.ended - run.started,
    root: root.kind,
  }
  const rows = exportRunTrajectories(store, runId)
  const metrics = extractMetrics(rows, root.id, run.verdict)
  if (run.verdict === 'error') return { ...base, failure: failureKind(run.error, requests), metrics }
  const { receipt } = rootEvidence(store, runId)
  if (!root.deliveryRef) throw new Error('Missing root delivery: ' + runId)
  const replay = await verifyDelivery(
    { store, config },
    root,
    root.deliveryRef,
    { upstreamRefs: {}, inheritedRefs: {} },
    AbortSignal.timeout(config.verifyTimeoutMs),
  )
  if (
    replay.receipt.executionError ||
    replay.receipt.exitCode !== receipt.exitCode ||
    replay.receipt.passed !== receipt.passed
  ) {
    throw new Error('Root replay disagrees: ' + runId)
  }
  const nodes = store.listNodes(runId)
  if (
    !requests.length ||
    !sessions.length ||
    sessions.some((s) => !s.traceRef) ||
    rows.length !== sessions.length ||
    rows.some((row) => !row.messages.length)
  ) {
    throw new Error('Missing trace: ' + runId)
  }
  return {
    ...base,
    receipt: root.receiptRef,
    replay: replay.receiptRef,
    delivery: root.deliveryRef,
    nodes: nodes.length,
    depth: Math.max(...nodes.map((n) => n.depth)),
    revisions: nodes.reduce((sum, n) => sum + n.revision, 0),
    passedDescendantsOnRootFailure: receipt.passed ? 0 : nodes.filter((n) => n.depth && n.state === 'passed').length,
    eligible: rows.filter((r) => r.sftEligible).length,
    metrics,
    roles: rows.map((row) => row.role),
    toolCalls: rows.flatMap((row) =>
      row.messages.flatMap((m) => (m.role === 'assistant' ? (m.tool_calls ?? []).map((c) => c.function.name) : [])),
    ),
  }
}

/** @param {string} dir */
async function report(dir) {
  const read = (/** @type {string} */ name) => JSON.parse(readFileSync(join(dir, name + '.json'), 'utf8'))
  const manifest = read('manifest')
  const { ref, arms, complete } = read('status')
  const { tasks, plan } = manifest
  if (
    fingerprint(manifest) !== ref ||
    !tasks.length ||
    !plan.length ||
    !isDeepStrictEqual(plan, schedule(tasks, plan.length / (2 * tasks.length))) ||
    arms.length > plan.length ||
    new Set(arms.map((/** @type {{ runId: string }} */ a) => a.runId)).size !== arms.length
  ) {
    throw new Error('Invalid manifest or duplicate run')
  }
  const store = new Store(dir)
  try {
    store.readBlob(ref)
    const records = []
    for (const [i, arm] of arms.entries()) {
      const { family, mode, index, round } = arm
      if (!isDeepStrictEqual({ family, mode, index, round }, plan[i])) throw new Error('Arm order mismatch')
      records.push(await audit(store, tasks[index], arm))
    }
    const finished = complete === true && records.length === plan.length && records.every((a) => !('failure' in a))
    const summary = finished ? summarize(records) : null
    if (finished && summary) {
      const sources = records.map(({ family, runId }) => ({ directory: '.', family, runId }))
      if (!existsSync(join(dir, 'corpus-input.json'))) publish(dir, 'corpus-input', { heldOut: [], sources })
      const columns = Object.keys(summary.pairs[0])
      const lines = summary.pairs.map((pair) =>
        Object.values(pair)
          .map((value) => (value === null ? '' : '"' + String(value).replaceAll('"', '""') + '"'))
          .join(','),
      )
      writeFileSync(join(dir, 'pairs.csv.tmp'), [columns.join(','), ...lines].join('\n') + '\n')
      renameSync(join(dir, 'pairs.csv.tmp'), join(dir, 'pairs.csv'))
    }
    publish(dir, 'report', { ref, revision: manifest.revision, complete: finished, records, summary })
    console.log(JSON.stringify({ complete: finished, summary }))
    if (!finished) process.exitCode = 1
  } finally {
    store.close()
  }
}

if (import.meta.main) {
  if (!process.argv[2]) throw new Error('Usage: node scripts/report.mjs paired-directory')
  await report(resolve(process.argv[2]))
}

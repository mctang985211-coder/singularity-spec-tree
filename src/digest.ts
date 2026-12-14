import {
  contribution,
  emptyToolSummary,
  partitionFeedback,
  summarizeSessionTools,
  type ToolSummary,
} from './contribution.ts'
import { failureKind } from './evidence.ts'
import { sessionStarts, type SessionStart } from './provenance.ts'
import { partitionDraft, topologicalWaves, verifierReceipt } from './schema.ts'
import type { Store } from './store.ts'
import { readRunTraces } from './trace.ts'

export type { ToolSummary }

export type RunFailureDigest = {
  runId: string
  name: string
  verdict: string
  error: string | null
  usage: ReturnType<Store['runUsage']>
  interruption: ReturnType<typeof failureKind> | null
  sessions: (ReturnType<Store['sessionUsage']>[number] & {
    error: string | null
    failure?: ReturnType<typeof failureKind> | 'sibling-cancellation'
    start: SessionStart | null
    toolSummary: ToolSummary
  })[]
  roleCosts: Record<string, { requests: number; committedTokens: number }>
  nodes: {
    id: string
    parentId: string | null
    dependsOn: string[]
    goal: string
    rationale: string | null
    stagedPartition?: { outcome: string; children: string[]; admitted: string[] }
    key: string
    depth: number
    kind: string | null
    state: string
    revision: number
    verifierOrigin: string | null
    error: string | null
    discoveredFacts: string | null
    repairEvidence?: string
    receipt: { passed: boolean; reward?: number; exitCode?: number | null; stderr?: string; stdout?: string } | null
  }[]
  deliveries: ReturnType<typeof contribution>
  partitions: ReturnType<typeof partitionFeedback>
  passedDescendantsOnRootFailure: number
}

/** Summarize only observable signals. Each session contributes once, even for nested partitions. */
export function developmentBrief(digest: RunFailureDigest, target: 'planner' | 'worker') {
  const { nodes, sessions, usage } = digest
  const root = nodes.find((node) => node.parentId === null)
  const byId = new Map(nodes.map((node) => [node.id, node]))
  const targetSessions = sessions.filter((s) => s.role.startsWith(target + '-'))
  const costly = (rows: typeof sessions) => [...rows]
    .sort((a, b) => b.committedTokens - a.committedTokens || b.toolSummary.totalCalls - a.toolSummary.totalCalls)
    .slice(0, 2)
    .map((s) => ({
      key: byId.get(s.nodeId)?.key, depth: byId.get(s.nodeId)?.depth, role: s.role,
      revision: s.start?.revision, tokens: s.committedTokens, tools: s.toolSummary.byTool,
      failure: s.failure, unknownRequests: s.unknownRequests,
      failedChecks: s.toolSummary.failedVerifiers, argumentErrors: s.toolSummary.argErrors,
      failedCommands: s.toolSummary.failedCommands, escalations: s.toolSummary.escalations,
    }))
  const repairs = sessions.filter((s) => s.role === 'planner-repair')
  const revisedWorkers = sessions.filter((s) => s.role.startsWith('worker-') && (s.start?.revision ?? 0) > 0)
  const partitions = digest.partitions.map((part) => {
    const children = nodes.filter((n) => n.parentId === part.nodeId)
    return {
      key: byId.get(part.nodeId)?.key,
      dependencyWaves: topologicalWaves(children),
      passed: part.childPasses,
      planTokens: part.planning.committedTokens,
      integrationTokens: part.integration.committedTokens,
      subtreeTokens: part.subtree.committedTokens,
    }
  })
  return {
    runId: digest.runId, verdict: digest.verdict, interruption: digest.interruption, usage,
    goal: root?.goal.slice(0, 400), decision: root?.kind, rationale: root?.rationale?.slice(0, 500),
    stagedPartitions: nodes.filter((n) => n.stagedPartition).map((n) => ({ key: n.key, ...n.stagedPartition })),
    targetSessions: targetSessions.length,
    targetInterrupted: targetSessions.filter((s) => s.failure && s.failure !== 'sibling-cancellation').length,
    targetCanceled: targetSessions.filter((s) => s.failure === 'sibling-cancellation').length,
    targetHotspots: costly(targetSessions),
    workerHotspots: target === 'planner' ? costly(sessions.filter((s) => s.role.startsWith('worker-'))) : undefined,
    privateOrRootCheckFailures: sessions.filter((s) => s.nodeId === root?.id)
      .reduce((sum, s) => sum + s.toolSummary.failedVerifiers, 0),
    passedDescendantsOnRootFailure: digest.passedDescendantsOnRootFailure,
    checkerRepairs: repairs.length,
    revisedWorkerTokens: revisedWorkers.reduce((sum, s) => sum + s.committedTokens, 0),
    partitions: partitions.slice(0, 3),
  }
}

/**
 * Build a trajectory digest for Research sessions with private oracle outputs redacted.
 */
export function buildFailureDigest(store: Store, runId: string): RunFailureDigest {
  const run = store.getRun(runId)
  const nodes = store.listNodes(runId)
  const nodeById = new Map(nodes.map((n) => [n.id, n]))
  const starts = sessionStarts(store, runId)
  const traces = readRunTraces(store, runId)
  const sessionById = new Map(store.listSessions(runId).map((s) => [s.id, s]))
  const requests = store.db.prepare('SELECT sessionId, status, error FROM requests WHERE runId=? ORDER BY started, rowid').all(runId)
  const sessions = store.sessionUsage(runId).map((session): RunFailureDigest['sessions'][number] => {
    const row = sessionById.get(session.id)
    const node = nodeById.get(session.nodeId)
    const trace = traces.get(session.id)
    let failure: RunFailureDigest['sessions'][number]['failure']
    if (row?.failureCode === 'output-limit' || row?.failureCode === 'budget') {
      failure = 'budget'
    } else if (row?.error) {
      failure = /Parallel sibling failed|Sibling ".*" requested upstream reopen|Child ".*" failed:/.test(row.error)
        ? 'sibling-cancellation'
        : failureKind(row.error, requests.filter((r) => r.sessionId === session.id))
    }
    return {
      ...session,
      failure,
      error: row?.error ? (node?.feedback === 'private' ? 'Private session failed' : row.error) : null,
      start: starts.get(session.id) ?? null,
      toolSummary: trace ? summarizeSessionTools(trace) : emptyToolSummary(),
    }
  })
  const roleCosts: RunFailureDigest['roleCosts'] = {}
  for (const session of sessions) {
    const cost = (roleCosts[session.role] ??= { requests: 0, committedTokens: 0 })
    cost.requests += session.requests
    cost.committedTokens += session.committedTokens
  }
  const privateRoot = nodes.find((node) => node.id === run.rootNodeId)?.feedback === 'private'
  return {
    runId,
    name: run.name,
    verdict: run.verdict,
    error: privateRoot && run.error ? 'Private root run failed' : run.error,
    usage: store.runUsage(runId),
    interruption: run.verdict === 'error' ? failureKind(run.error, requests) : null,
    sessions,
    roleCosts,
    deliveries: contribution(store, nodes, traces),
    partitions: partitionFeedback(nodes, sessions),
    nodes: nodes.map((n) => {
      const rec = n.receiptRef ? store.readJson(n.receiptRef, verifierReceipt) : null
      const draft = n.partitionFallback ? store.readJson(n.partitionFallback.draftRef, partitionDraft) : n.partitionDraft
      return {
        id: n.id,
        parentId: n.parentId,
        dependsOn: n.dependsOn,
        goal: n.goal,
        rationale: n.partitionDraft?.rationale ?? n.rationale,
        stagedPartition: draft && {
          outcome: n.partitionFallback?.reason ?? 'pending',
          children: draft.children.map((c) => c.key),
          admitted: draft.verifiers.map((v) => v.key),
        },
        key: n.key,
        depth: n.depth,
        kind: n.kind,
        state: n.state,
        revision: n.revision,
        verifierOrigin: n.verifierOrigin,
        error: n.feedback === 'private' && n.error ? 'Private task failed' : n.error,
        discoveredFacts: n.discoveredFacts,
        repairEvidence: n.repairEvidence,
        receipt:
          rec &&
          (n.feedback === 'private'
            ? {
                passed: rec.passed,
                ...(rec.reward !== undefined ? { reward: rec.reward } : {}),
              }
            : {
                passed: rec.passed,
                ...(rec.reward !== undefined ? { reward: rec.reward } : {}),
                exitCode: rec.exitCode,
                stdout: rec.stdout.slice(0, 1500),
                stderr: rec.stderr.slice(0, 1500),
              }),
      }
    }),
    passedDescendantsOnRootFailure:
      run.verdict === 'fail' ? nodes.filter((n) => n.depth > 0 && n.state === 'passed').length : 0,
  }
}

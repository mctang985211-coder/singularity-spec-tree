import { isDeepStrictEqual } from 'node:util'
import { hasPrivateOracle } from './evidence.ts'
import { paretoFrontier, scoreFromRun, type ParetoCandidateSummary, type TaskCandidateScore } from './pareto.ts'
import { methodBundle } from './schema.ts'
import type { Store } from './store.ts'

type HistoryRow = {
  researchId: string
  baseMethodRef: string
  candidateRef: string
  summary: string
  sources: string
}

// A Method reference can be shared by many unrelated experiments (especially
// the empty Method). Scope history by the development runs that produced it.
export function researchContext(
  store: Store,
  role: 'planner' | 'worker',
  runIds: readonly string[],
  frontier: readonly ParetoCandidateSummary[] = [],
) {
  const allowed = new Set(runIds)
  const tasks = runIds.map((id) => {
    const run = store.getRun(id)
    if (!run.rootNodeId) throw new Error('Missing development root')
    const root = store.getNode(run.rootNodeId)
    if (!hasPrivateOracle(root)) throw new Error('Development requires an independent private oracle')
    return { run, root }
  })
  const scores: TaskCandidateScore[] = []
  const labels = new Map<string, string>()
  const sources = new Map<string, string>()
  const lookup = store.db.prepare('SELECT rootNodeId, configRef, methodRef, verdict FROM runs WHERE id=?')
  for (const item of frontier) {
    for (const [key, score] of Object.entries(item.scoresByTask)) {
      if (key !== score.taskKey || score.methodRef !== item.methodRef) throw new Error('Inconsistent frontier score')
      const run = lookup.get(score.runId)
      if (!run?.rootNodeId || run.methodRef !== item.methodRef) continue
      if (run.verdict !== 'pass' && run.verdict !== 'fail') continue
      const root = store.getNode(String(run.rootNodeId))
      // Only compare the same frozen task. Recompute scores from receipts.
      const task = tasks.find((t) =>
        t.run.configRef === run.configRef && t.root.inputsRef === root.inputsRef &&
        t.root.goal === root.goal && isDeepStrictEqual(t.root.outputs, root.outputs) &&
        t.root.verifierRef === root.verifierRef && isDeepStrictEqual(t.root.verifier, root.verifier),
      )
      if (!task) continue
      if ((labels.has(task.run.id) && labels.get(task.run.id) !== key) ||
          (sources.has(key) && sources.get(key) !== task.run.id)) {
        throw new Error('Conflicting development task labels in frontier')
      }
      labels.set(task.run.id, key)
      sources.set(key, task.run.id)
      scores.push(scoreFromRun(store, score.runId, key))
      allowed.add(score.runId)
    }
  }
  const rows = store.db.prepare(`
    SELECT runs.id AS researchId, runs.methodRef AS baseMethodRef, candidateRef, summary,
      (SELECT json_group_array(developmentId) FROM research_sources WHERE researchId=runs.id) AS sources
    FROM proposals JOIN runs ON runs.id=proposals.researchId
    WHERE runs.name=? AND runs.verdict='completed' AND EXISTS (
      SELECT 1 FROM research_sources s WHERE s.researchId=runs.id
    ) AND NOT EXISTS (
      SELECT 1 FROM research_sources s WHERE s.researchId=runs.id
      AND s.developmentId NOT IN (SELECT value FROM json_each(?))
    ) ORDER BY runs.started, runs.id
  `).all('rsi-research:' + role, JSON.stringify([...allowed])) as HistoryRow[]
  const history = rows.map((row) => ({ ...row, sources: JSON.parse(row.sources) as string[] }))
  const { frontier: survivors, dominated } = paretoFrontier(scores)
  const comparisons = [...survivors, ...dominated].map(({ scoresByTask, ...summary }, index) => {
    const guidance = store.readJson(summary.methodRef, methodBundle)[role]
    return {
      ...summary,
      status: index < survivors.length ? 'frontier' : 'dominated',
      guidance: guidance.slice(0, 2000),
      guidanceTruncated: guidance.length > 2000,
      tasks: Object.values(scoresByTask).map(({ taskKey, passed, reward, knownTokens, committedTokens, revisions }) =>
        ({ taskKey, passed, reward, knownTokens, committedTokens, revisions })),
    }
  })
  return { history, comparisons }
}

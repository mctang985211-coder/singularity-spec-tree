import { isDeepStrictEqual } from 'node:util'
import { z } from 'zod'
import { rootEvidence } from './evidence.ts'
import { shaRef } from './schema.ts'
import type { Store } from './store.ts'

// Bucket once, independently of the opponent. Pairwise epsilon ties can form
// cycles when cost breaks ties. Missing measurements are incomparable.
export function rewardRank(value: number): number {
  return Number(value.toFixed(9))
}

const nonNegInt = z.number().int().nonnegative()

export const taskCandidateScore = z.strictObject({
  methodRef: shaRef,
  taskKey: z.string().min(1),
  runId: z.string().min(1),
  passed: z.boolean(),
  reward: z.number().optional(),
  knownTokens: nonNegInt,
  committedTokens: nonNegInt,
  unknownRequests: nonNegInt,
  revisions: nonNegInt,
}).refine((score) => score.committedTokens >= score.knownTokens, 'Invalid token interval')
export type TaskCandidateScore = z.infer<typeof taskCandidateScore>

export const paretoCandidateSummary = z.strictObject({
  methodRef: shaRef,
  tasksEvaluated: nonNegInt,
  passed: nonNegInt,
  meanReward: z.number().optional(),
  knownTokens: nonNegInt,
  committedTokens: nonNegInt,
  unknownRequests: nonNegInt,
  revisions: nonNegInt,
  eliteTasks: z.array(z.string().min(1)),
  scoresByTask: z.record(z.string().min(1), taskCandidateScore),
})
export type ParetoCandidateSummary = z.infer<typeof paretoCandidateSummary>

export const paretoFrontierResult = z.strictObject({
  frontier: z.array(paretoCandidateSummary),
  dominated: z.array(paretoCandidateSummary),
  eliteByTask: z.record(z.string().min(1), z.array(shaRef)),
})
export type ParetoFrontierResult = z.infer<typeof paretoFrontierResult>

type CandidateScores = ParetoCandidateSummary | Readonly<Record<string, TaskCandidateScore>>

function hasFiniteReward(score: TaskCandidateScore): score is TaskCandidateScore & { reward: number } {
  return score.reward !== undefined && Number.isFinite(score.reward)
}

function isSummary(candidate: CandidateScores): candidate is ParetoCandidateSummary {
  return typeof (candidate as ParetoCandidateSummary).tasksEvaluated === 'number'
}

function scoresMap(candidate: CandidateScores): Readonly<Record<string, TaskCandidateScore>> {
  return isSummary(candidate) ? candidate.scoresByTask : candidate
}

function compareRewardDesc(a: ParetoCandidateSummary, b: ParetoCandidateSummary): number {
  if ((a.meanReward !== undefined) !== (b.meanReward !== undefined)) return b.meanReward !== undefined ? 1 : -1
  if (a.meanReward !== undefined && b.meanReward !== undefined) {
    return rewardRank(b.meanReward) - rewardRank(a.meanReward)
  }
  return 0
}

function comparePromotionRank(a: ParetoCandidateSummary, b: ParetoCandidateSummary): number {
  return (
    b.passed - a.passed || compareRewardDesc(a, b) || a.committedTokens - b.committedTokens ||
    a.revisions - b.revisions || a.methodRef.localeCompare(b.methodRef)
  )
}

function compareFrontierRank(a: ParetoCandidateSummary, b: ParetoCandidateSummary): number {
  return b.eliteTasks.length - a.eliteTasks.length || comparePromotionRank(a, b)
}

function compareOutcome(a: TaskCandidateScore, b: TaskCandidateScore): -1 | 0 | 1 | null {
  if (a.passed !== b.passed) return a.passed ? 1 : -1
  if (hasFiniteReward(a) !== hasFiniteReward(b)) return null
  if (hasFiniteReward(a) && hasFiniteReward(b)) {
    const delta = rewardRank(a.reward) - rewardRank(b.reward)
    if (delta > 0) return 1
    if (delta < 0) return -1
  }
  return 0
}

/** Return true iff `a` strictly beats `b` on one task under conservative bounds. */
export function taskBeats(a: TaskCandidateScore, b: TaskCandidateScore): boolean {
  const cmp = compareOutcome(a, b)
  if (cmp !== 0) return cmp === 1
  return a.committedTokens < b.knownTokens || (a.revisions < b.revisions && a.committedTokens <= b.knownTokens)
}

/** Return true iff `a` is provably no-worse than `b` on one task. */
export function taskNoWorse(a: TaskCandidateScore, b: TaskCandidateScore): boolean {
  const cmp = compareOutcome(a, b)
  if (cmp !== 0) return cmp === 1
  const tokensOk =
    a.committedTokens <= b.knownTokens ||
    (a.unknownRequests === 0 && b.unknownRequests === 0 && a.committedTokens === b.committedTokens)
  return tokensOk && !taskBeats(b, a)
}

/** Return true iff `a` conservatively dominates `b` across every task in `taskKeys`. */
export function dominates(a: CandidateScores, b: CandidateScores, taskKeys: readonly string[]): boolean {
  if (!taskKeys.length) return false
  const mapA = scoresMap(a)
  const mapB = scoresMap(b)
  let anyBetter = false
  for (const key of taskKeys) {
    if (!Object.hasOwn(mapA, key) || !Object.hasOwn(mapB, key)) return false
    if (!taskNoWorse(mapA[key], mapB[key])) return false
    if (taskBeats(mapA[key], mapB[key])) anyBetter = true
  }
  return anyBetter
}

/** Extract the GEPA Pareto frontier retaining non-dominated candidates and per-task elites. */
export function paretoFrontier(scores: readonly TaskCandidateScore[]): ParetoFrontierResult {
  const byMethod = new Map<string, Map<string, TaskCandidateScore>>()
  const allTasks = new Set<string>()
  for (const raw of scores) {
    const score = taskCandidateScore.parse(raw)
    allTasks.add(score.taskKey)
    const tasks = byMethod.get(score.methodRef) ?? new Map<string, TaskCandidateScore>()
    byMethod.set(score.methodRef, tasks)
    const existing = tasks.get(score.taskKey)
    if (existing) {
      if (!isDeepStrictEqual(existing, score)) throw new Error(`Conflicting score for (${score.methodRef}, ${score.taskKey})`)
      continue
    }
    tasks.set(score.taskKey, score)
  }

  const eliteByTask: Record<string, string[]> = {}
  const elitesByMethod = new Map<string, string[]>(Array.from(byMethod.keys(), (ref) => [ref, []]))
  for (const taskKey of [...allTasks].sort()) {
    const participants = Array.from(byMethod.values(), (m) => m.get(taskKey)).filter((s): s is TaskCandidateScore => !!s)
    const elites = participants
      .filter((s) => !participants.some((o) => o.methodRef !== s.methodRef && taskBeats(o, s)))
      .map((s) => s.methodRef)
      .sort()
    eliteByTask[taskKey] = elites
    for (const ref of elites) elitesByMethod.get(ref)?.push(taskKey)
  }

  const summaries: ParetoCandidateSummary[] = Array.from(byMethod.entries(), ([methodRef, tasks]) => {
    const entries = [...tasks.entries()].sort(([a], [b]) => a.localeCompare(b))
    const rewards = entries.map(([, s]) => s).filter(hasFiniteReward).map((s) => s.reward)
    const meanReward = rewards.length ? rewards.reduce((a, b) => a + b, 0) / rewards.length : undefined
    return {
      methodRef,
      tasksEvaluated: entries.length,
      passed: entries.filter(([, s]) => s.passed).length,
      ...(meanReward !== undefined ? { meanReward } : {}),
      knownTokens: entries.reduce((sum, [, s]) => sum + s.knownTokens, 0),
      committedTokens: entries.reduce((sum, [, s]) => sum + s.committedTokens, 0),
      unknownRequests: entries.reduce((sum, [, s]) => sum + s.unknownRequests, 0),
      revisions: entries.reduce((sum, [, s]) => sum + s.revisions, 0),
      eliteTasks: elitesByMethod.get(methodRef) ?? [],
      scoresByTask: Object.fromEntries(entries),
    }
  })

  const frontier: ParetoCandidateSummary[] = []
  const dominated: ParetoCandidateSummary[] = []
  for (const c of summaries) {
    const keys = Object.keys(c.scoresByTask)
    const lost = summaries.some((o) => o.methodRef !== c.methodRef && dominates(o, c, keys))
    ;(lost && c.eliteTasks.length === 0 ? dominated : frontier).push(c)
  }
  frontier.sort(compareFrontierRank)
  dominated.sort(compareFrontierRank)
  return { frontier, dominated, eliteByTask }
}

/** Deterministically pick a parent from the Pareto frontier weighted by elite task count. */
export function selectFrontierParent(frontier: readonly ParetoCandidateSummary[], stepIndex: number): ParetoCandidateSummary {
  if (!frontier.length) throw new Error('Cannot select parent from empty Pareto frontier')
  if (!Number.isInteger(stepIndex) || stepIndex < 0) throw new Error(`Invalid frontier step index: ${String(stepIndex)}`)
  const ranked = [...frontier].sort(compareFrontierRank)
  const maxWeight = ranked.reduce((max, item) => Math.max(max, Math.max(1, item.eliteTasks.length)), 1)
  const schedule: ParetoCandidateSummary[] = []
  for (let round = 1; round <= maxWeight; round++) {
    for (const item of ranked) {
      if (Math.max(1, item.eliteTasks.length) >= round) schedule.push(item)
    }
  }
  return schedule[stepIndex % schedule.length]
}

/** Pick the strongest non-baseline frontier candidate for frozen held-out evaluation. */
export function selectPromotionCandidate(
  frontier: readonly ParetoCandidateSummary[],
  baselineRef: string,
): ParetoCandidateSummary | null {
  const candidates = frontier.filter((item) => item.methodRef !== baselineRef)
  return candidates.length ? candidates.sort(comparePromotionRank)[0] : null
}

/** Extract a TaskCandidateScore from a terminal private root run in the Store. */
export function scoreFromRun(store: Store, runId: string, taskKey: string): TaskCandidateScore {
  const { run, receipt } = rootEvidence(store, runId)
  const usage = store.runUsage(runId)
  const revisions = store.listNodes(runId).reduce((sum, node) => sum + node.revision, 0)
  return taskCandidateScore.parse({
    methodRef: run.methodRef,
    taskKey,
    runId,
    passed: receipt.passed,
    ...(receipt.reward !== undefined ? { reward: receipt.reward } : {}),
    knownTokens: usage.knownTokens,
    committedTokens: usage.committedTokens,
    unknownRequests: usage.unknownRequests,
    revisions,
  })
}

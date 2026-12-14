import { randomUUID } from 'node:crypto'
import { lstatSync, mkdirSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { isDeepStrictEqual } from 'node:util'
import { z } from 'zod'
import { ToolArgsError } from '@deepseek-ai/dsh-tools'
import { buildFailureDigest, developmentBrief } from './digest.ts'
import { researchContext } from './research-context.ts'
import { rootEvidence } from './evidence.ts'
import { readTextBundle } from './inputs.ts'
import { runTrackedSession, tool, type SessionRunner } from './llm.ts'
import { rewardRank, type ParetoCandidateSummary } from './pareto.ts'
import { researchPrompt } from './prompts.ts'
import { Sandbox, sandboxCommandTool, sandboxFileTools } from './sandbox.ts'
import { type MethodBundle, type RunConfig } from './schema.ts'
import type { Store } from './store.ts'

export { buildFailureDigest } from './digest.ts'
export type { RunFailureDigest, ToolSummary } from './digest.ts'

export type MethodEvalSummary = {
  passed: number
  total: number
  knownTokens?: number
  committedTokens: number
  revisions: number
  unknownRequests?: number
}

export function compareMethodRuns(
  baseline: MethodEvalSummary,
  candidate: MethodEvalSummary,
): { promote: boolean; reason: string } {
  if (candidate.total !== baseline.total || candidate.total === 0) {
    throw new Error('Method comparison requires matching non-empty benchmark denominators')
  }
  if (candidate.passed > baseline.passed) {
    return {
      promote: true,
      reason: `Root pass count improved (${String(baseline.passed)} -> ${String(candidate.passed)}/${String(candidate.total)})`,
    }
  }
  if (candidate.passed < baseline.passed) {
    return {
      promote: false,
      reason: `Root pass count regressed (${String(baseline.passed)} -> ${String(candidate.passed)}/${String(candidate.total)})`,
    }
  }
  if (candidate.passed === 0) {
    return { promote: false, reason: 'No candidate run passed the root oracle' }
  }
  const baseLower = baseline.knownTokens ?? ((baseline.unknownRequests ?? 0) > 0 ? 0 : baseline.committedTokens)
  if (baseLower > 0 && candidate.committedTokens < baseLower * 0.9) {
    return {
      promote: true,
      reason: `Equal passes (${String(candidate.passed)}) with >=10% lower conservative tokens (${String(baseLower)} -> ${String(candidate.committedTokens)})`,
    }
  }
  if (
    baseline.revisions >= 2 &&
    candidate.revisions <= Math.floor(baseline.revisions * 0.5) &&
    baseLower > 0 &&
    candidate.committedTokens <= baseLower
  ) {
    return {
      promote: true,
      reason: `Equal passes (${String(candidate.passed)}) with >=50% fewer revisions (${String(baseline.revisions)} -> ${String(candidate.revisions)}) and non-increasing tokens (${String(baseLower)} -> ${String(candidate.committedTokens)})`,
    }
  }
  if ((baseline.unknownRequests ?? 0) > 0 || (candidate.unknownRequests ?? 0) > 0) {
    return { promote: false, reason: 'Token use is unknown for one or more requests (conservative bound not met)' }
  }
  return {
    promote: false,
    reason: `No verified improvement (passes=${String(candidate.passed)}/${String(candidate.total)}, tokens=${String(baseline.committedTokens)} -> ${String(candidate.committedTokens)}, revisions=${String(baseline.revisions)} -> ${String(candidate.revisions)})`,
  }
}

type MethodRun = { store: Store; runId: string }

function methodEvidence({ store, runId }: MethodRun) {
  const run = store.getRun(runId)
  if (!run.rootNodeId || run.ended === null) throw new Error(`Run has not finished: ${runId}`)
  const root = store.getNode(run.rootNodeId)
  const valid = run.verdict === 'pass' || run.verdict === 'fail'
  const receipt = valid ? rootEvidence(store, runId).receipt : null
  return {
    snapshot: {
      config: run.configRef,
      goal: root.goal,
      outputs: root.outputs,
      inputs: root.inputsRef,
      verifier: root.verifier,
      feedback: root.feedback,
    },
    evidence: {
      runId,
      methodRef: run.methodRef,
      rootReceiptRef: valid ? root.receiptRef : null,
      ...(receipt?.reward !== undefined ? { reward: receipt.reward } : {}),
      verdict: valid ? run.verdict : 'incomplete',
      usage: store.runUsage(runId),
      revisions: store.listNodes(runId).reduce((total, node) => total + node.revision, 0),
    },
  }
}

export function comparePairedMethodRuns(pairs: readonly { baseline: MethodRun; candidate: MethodRun }[]) {
  if (!pairs.length) throw new Error('Method evaluation requires at least one frozen case')
  const seen = new Set<string>()
  const evidence = pairs.map(({ baseline, candidate }) => {
    for (const arm of [baseline, candidate]) {
      if (seen.has(arm.runId)) throw new Error(`Repeated evaluation run: ${arm.runId}`)
      seen.add(arm.runId)
    }
    const base = methodEvidence(baseline)
    const next = methodEvidence(candidate)
    if (!isDeepStrictEqual(base.snapshot, next.snapshot)) {
      throw new Error(
        `Method evaluation requires matching input, verifier and config snapshots: ${baseline.runId}, ${candidate.runId}`,
      )
    }
    return { baseline: base.evidence, candidate: next.evidence, inputRef: base.snapshot.inputs }
  })
  const first = evidence[0]
  if (
    evidence.some(
      ({ baseline, candidate }) =>
        baseline.methodRef !== first.baseline.methodRef || candidate.methodRef !== first.candidate.methodRef,
    )
  ) {
    throw new Error('Method evaluation requires one baseline Method and one candidate Method')
  }
  const incomplete = evidence.find(
    ({ baseline, candidate }) => !baseline.rootReceiptRef || !candidate.rootReceiptRef,
  )
  if (incomplete) {
    return {
      promote: false,
      reason: `Incomplete paired root evaluation for input ${incomplete.inputRef}`,
      evidence,
    }
  }
  const regression = evidence.find(
    ({ baseline, candidate }) => baseline.verdict === 'pass' && candidate.verdict !== 'pass',
  )
  if (regression) {
    return {
      promote: false,
      reason: `Previously accepted case regressed for input ${regression.inputRef}`,
      evidence,
    }
  }
  if (first.baseline.methodRef === first.candidate.methodRef) {
    return { promote: false, reason: 'Baseline and candidate use the same Method reference', evidence }
  }
  const lowerReward = evidence.find(({ baseline, candidate }) =>
    baseline.verdict === 'pass' && baseline.reward !== undefined &&
    (candidate.reward === undefined || rewardRank(candidate.reward) < rewardRank(baseline.reward)),
  )
  if (lowerReward) {
    return { promote: false, reason: 'Accepted root reward regressed or missing for input ' + lowerReward.inputRef, evidence }
  }
  const summarize = (arm: 'baseline' | 'candidate'): MethodEvalSummary => ({
    passed: evidence.filter((pair) => pair[arm].verdict === 'pass').length,
    total: evidence.length,
    knownTokens: evidence.reduce((sum, pair) => sum + pair[arm].usage.knownTokens, 0),
    committedTokens: evidence.reduce((sum, pair) => sum + pair[arm].usage.committedTokens, 0),
    unknownRequests: evidence.reduce((sum, pair) => sum + pair[arm].usage.unknownRequests, 0),
    revisions: evidence.reduce((sum, pair) => sum + pair[arm].revisions, 0),
  })
  return { ...compareMethodRuns(summarize('baseline'), summarize('candidate')), evidence }
}

const SubmitMethodArgs = z.strictObject({
  summary: z.string().trim().min(1),
})

export async function proposeMethod(p: {
  store: Store
  runner: SessionRunner
  config: RunConfig
  baseMethod: MethodBundle
  runIds: readonly string[]
  targetRole: 'planner' | 'worker'
  frontier?: readonly ParetoCandidateSummary[]
  signal?: AbortSignal
}): Promise<{ candidate: MethodBundle; summary: string; runId: string }> {
  if (!p.runIds.length) throw new Error('Method research requires at least one development run')
  if (new Set(p.runIds).size !== p.runIds.length) throw new Error('Repeated development run')
  const baseRef = p.store.putJson(p.baseMethod)
  const configRef = p.store.putJson(p.config)
  for (const id of p.runIds) {
    const run = p.store.getRun(id)
    if (!run.rootNodeId || run.ended === null) throw new Error(`Expected a finished development run: ${id}`)
    if (run.verdict === 'pass' || run.verdict === 'fail') rootEvidence(p.store, id)
    if (run.methodRef !== baseRef) throw new Error('Development Method mismatch')
    if (run.configRef !== configRef) throw new Error('Development config mismatch')
  }
  const { history, comparisons } = researchContext(p.store, p.targetRole, p.runIds, p.frontier)
  const digests = p.runIds.map((id) => buildFailureDigest(p.store, id))
  const brief = digests.slice(0, 4).map((digest) => developmentBrief(digest, p.targetRole))
  const model = p.config.models.research ?? p.config.models.planner
  const scratch = join(p.store.root, 'work', `rsi-${randomUUID().slice(0, 8)}`)
  const workDir = join(scratch, 'work')
  const candidateDir = join(workDir, 'candidate')
  const methodDir = join(scratch, 'method')
  const trajDir = join(scratch, 'trajectories')
  for (const d of [workDir, candidateDir, methodDir, trajDir]) mkdirSync(d, { recursive: true })

  const currentMd = p.targetRole === 'planner' ? p.baseMethod.planner : p.baseMethod.worker
  const currentFiles = p.targetRole === 'worker' ? p.baseMethod.workerFiles : {}
  for (const dest of [methodDir, candidateDir]) {
    writeFileSync(join(dest, 'METHOD.md'), currentMd, 'utf8')
    if (Object.keys(currentFiles).length) {
      const ref = p.store.putTextFiles('method', currentFiles, 0o755)
      p.store.materialize(ref, dest)
    }
  }
  writeFileSync(join(trajDir, 'digests.json'), JSON.stringify(digests, null, 2) + '\n', 'utf8')
  if (p.frontier?.length) {
    writeFileSync(join(trajDir, 'frontier.json'), JSON.stringify(comparisons, null, 2) + '\n', 'utf8')
  }
  writeFileSync(join(trajDir, 'history.json'), JSON.stringify(history, null, 2))
  const sandbox = new Sandbox({
    work: workDir,
    readonly: [
      { source: methodDir, target: '/method' },
      { source: trajDir, target: '/trajectories' },
    ],
    env: p.config.env,
    network: false,
  })

  const submission: { value?: { candidate: MethodBundle; summary: string; candidateRef: string } } = {}
  const tools = [
    ...sandboxFileTools(sandbox),
    sandboxCommandTool(sandbox, Math.min(30_000, p.config.commandMs)),
    tool(
      'submit',
      'Freeze /work/candidate now. Summarize evidence, trigger, action, expected effect and regression risk. Keep the original unchanged if the evidence is insufficient. Correct validation errors in this session.',
      SubmitMethodArgs,
      (args, exec) => {
        if (submission.value) throw new ToolArgsError(['Method already submitted'])
        sandbox.assertIdle()
        let edited: Record<string, string>
        try {
          if (!lstatSync(candidateDir).isDirectory()) throw new Error('Expected a candidate directory')
          edited = readTextBundle(candidateDir, p.store, p.config.maxArtifactBytes, 'method')
        } catch (cause) {
          throw new ToolArgsError([String(cause)])
        }
        if (!Object.hasOwn(edited, 'METHOD.md')) throw new ToolArgsError(['Missing candidate METHOD.md'])
        const nextMd = edited['METHOD.md']
        delete edited['METHOD.md']
        if (p.targetRole === 'planner' && Object.keys(edited).length > 0) {
          throw new ToolArgsError(['Planner Method supports METHOD.md only. Move helpers and scratch files outside candidate.'])
        }
        const candidate: MethodBundle = p.targetRole === 'planner'
          ? { ...p.baseMethod, planner: nextMd }
          : { ...p.baseMethod, worker: nextMd, workerFiles: edited }
        const candidateRef = p.store.putJson(candidate)
        exec.signal.throwIfAborted()
        submission.value = { candidate, summary: args.summary, candidateRef }
        exec.concludeTurn()
        return { submitted: true, unchanged: candidateRef === baseRef, candidateRef }
      },
    ),
  ]

  const runId = randomUUID()
  const runStarted = Date.now()
  const deadline = AbortSignal.timeout(p.config.budget.wallMs)
  p.store.createRun({
    id: runId,
    name: `rsi-research:${p.targetRole}`,
    configRef,
    methodRef: baseRef,
  })
  try {
    const source = p.store.db.prepare('INSERT INTO research_sources VALUES (?, ?)')
    for (const id of p.runIds) source.run(runId, id)
    await runTrackedSession(p.store, p.runner, {
      runId,
      nodeId: runId,
      role: 'research',
      model,
      config: p.config,
      runStarted,
      prompt: researchPrompt,
      isComplete: () => submission.value !== undefined,
      assignment: [
        `Target role: ${p.targetRole}`,
        p.targetRole === 'planner'
          ? 'Built in: compare a leaf with the smallest useful DAG, freeze shared interfaces, enforce a minimum request floor, check syntax, and probe three invalid candidates. Authors can dry-run a verifier with test_verifier on tiny ephemeral witnesses before commit_verifier. A truncated author can force direct delivery before activation. Each author has one output allowance per request. Expansion commits a leaf or partition. Verifier authoring commits a checker. Repair edits the checker through commit_repair and the scheduler reruns the Worker automatically. Planner can read public text and inspect budget. Worker code edits and requests for additional evidence are outside Planner capabilities.'
          : 'Built in: verify public behavior, test a semantic near miss for child submissions, use bounded private retries, reopen defective dependencies and repair from restored drafts.',
        `Parent Method: ${baseRef}. Edit /work/candidate/METHOD.md. ${p.targetRole === 'planner' ? 'Planner receives only this file.' : 'Keep only reusable helper files alongside it.'}`,
        `/method and /work/candidate initially contain identical files: ${JSON.stringify(['METHOD.md', ...Object.keys(currentFiles)])}`,
        currentMd.trim() ? 'Read /method/METHOD.md before editing.' : 'Cold start: both copies of METHOD.md are empty.',
        `Development evidence (first ${String(brief.length)} of ${String(digests.length)}, full records in /trajectories/digests.json):`,
        JSON.stringify(brief),
        comparisons.length ? 'Compare the same task across Methods in /trajectories/frontier.json. Identify a conditional rule that preserves wins while addressing a loss.' : '',
        history.length ? 'Read /trajectories/history.json to avoid repeating earlier proposals.' : '/trajectories/history.json is empty.',
        'Finish via submit with the summary string. The tool snapshots the whole candidate directory.',
      ].filter(Boolean).join('\n'),
      tools,
      signal: p.signal ? AbortSignal.any([p.signal, deadline]) : deadline,
      beforeDispose: () => sandbox.drain(),
    })

    if (!submission.value) throw new Error('Research session ended without calling submit')
    const { candidate, candidateRef, summary } = submission.value
    p.store.transact(() => {
      p.store.db
        .prepare('INSERT INTO proposals(researchId,candidateRef,summary) VALUES (?,?,?)')
        .run(runId, candidateRef, summary)
      p.store.finishRun(runId, 'completed')
    })
    return { candidate, summary, runId }
  } catch (cause) {
    p.store.finishRun(runId, 'error', String(cause))
    throw cause
  } finally {
    rmSync(scratch, { recursive: true, force: true })
  }
}

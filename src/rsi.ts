import { randomUUID } from 'node:crypto'
import { lstatSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { isDeepStrictEqual } from 'node:util'
import { z } from 'zod'
import {
  contribution,
  emptyToolSummary,
  partitionFeedback,
  summarizeSessionTools,
  type ToolSummary,
} from './contribution.ts'
import { rootEvidence } from './evidence.ts'
import { parseDshTrace } from './export.ts'
import { runTrackedSession, tool, type SessionRunner } from './llm.ts'
import { researchPrompt } from './prompts.ts'
import { sessionStarts, type SessionStart } from './provenance.ts'
import { Sandbox, sandboxCommandTool, sandboxFileTools } from './sandbox.ts'
import { verifierReceipt, type MethodBundle, type RunConfig } from './schema.ts'
import type { Store } from './store.ts'

export type { ToolSummary }

export type RunFailureDigest = {
  runId: string
  name: string
  verdict: string
  error: string | null
  usage: ReturnType<Store['runUsage']>
  sessions: (ReturnType<Store['sessionUsage']>[number] & {
    error: string | null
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
    key: string
    depth: number
    kind: string | null
    state: string
    revision: number
    verifierOrigin: string | null
    error: string | null
    discoveredFacts: string | null
    repairEvidence?: string
    receipt: { passed: boolean; exitCode?: number | null; stderr?: string; stdout?: string } | null
  }[]
  deliveries: ReturnType<typeof contribution>
  partitions: ReturnType<typeof partitionFeedback>
  passedDescendantsOnRootFailure: number
}

export function buildFailureDigest(store: Store, runId: string): RunFailureDigest {
  const run = store.getRun(runId)
  const nodes = store.listNodes(runId)
  const nodeById = new Map(nodes.map((n) => [n.id, n]))
  const starts = sessionStarts(store, runId)
  const sessionById = new Map(store.listSessions(runId).map((s) => [s.id, s]))
  const sessions = store.sessionUsage(runId).map((session) => {
    const row = sessionById.get(session.id)
    const node = nodeById.get(session.nodeId)
    const trace = row?.traceRef ? parseDshTrace(store.readBlob(row.traceRef).toString('utf8')) : null
    return {
      ...session,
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
    sessions,
    roleCosts,
    deliveries: contribution(store, nodes),
    partitions: partitionFeedback(nodes, sessions),
    nodes: nodes.map((n) => {
      const rec = n.receiptRef ? store.readJson(n.receiptRef, verifierReceipt) : null
      return {
        id: n.id,
        parentId: n.parentId,
        dependsOn: n.dependsOn,
        goal: n.goal,
        rationale: n.rationale,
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
            ? { passed: rec.passed }
            : {
                passed: rec.passed,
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
  if (valid) rootEvidence(store, runId)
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
  summary: z.string().min(1),
})

function readTreeFiles(root: string, prefix = ''): Record<string, string> {
  const out: Record<string, string> = {}
  for (const name of readdirSync(root).sort()) {
    const abs = join(root, name)
    const rel = prefix ? `${prefix}/${name}` : name
    const st = lstatSync(abs)
    if (st.isDirectory()) Object.assign(out, readTreeFiles(abs, rel))
    else if (st.isFile()) out[rel] = readFileSync(abs, 'utf8')
    else throw new Error(`Invalid Method entry: ${rel}`)
  }
  return out
}

export async function proposeMethod(p: {
  store: Store
  runner: SessionRunner
  config: RunConfig
  baseMethod: MethodBundle
  runIds: readonly string[]
  targetRole: 'planner' | 'worker'
  signal?: AbortSignal
}): Promise<{ candidate: MethodBundle; summary: string; runId: string }> {
  if (!p.runIds.length) throw new Error('Method research requires at least one development run')
  if (new Set(p.runIds).size !== p.runIds.length) throw new Error('Repeated development run')
  const baseRef = p.store.putJson(p.baseMethod)
  for (const id of p.runIds) {
    const run = p.store.getRun(id)
    if (!run.rootNodeId || run.ended === null) throw new Error(`Expected a finished development run: ${id}`)
    if (run.verdict === 'pass' || run.verdict === 'fail') rootEvidence(p.store, id)
    if (run.methodRef !== baseRef) throw new Error('Development Method mismatch')
  }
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
  const digests = p.runIds.map((id) => buildFailureDigest(p.store, id))
  writeFileSync(join(trajDir, 'digests.json'), JSON.stringify(digests, null, 2) + '\n', 'utf8')

  const history = p.store.db
    .prepare(
      `
    SELECT runs.id AS researchId, candidateRef, summary, evaluation, transfer,
      (SELECT json_group_array(developmentId) FROM research_sources WHERE researchId=runs.id) AS sources
    FROM proposals
    JOIN runs ON runs.id=proposals.researchId
    WHERE runs.name=? AND runs.methodRef=? AND EXISTS (
      SELECT 1 FROM research_sources s WHERE s.researchId=runs.id
    ) AND NOT EXISTS (
      SELECT 1 FROM research_sources s WHERE s.researchId=runs.id
      AND s.developmentId NOT IN (SELECT value FROM json_each(?))
    ) ORDER BY runs.started, runs.id
  `,
    )
    .all('rsi-research:' + p.targetRole, baseRef, JSON.stringify(p.runIds))
    .map((row) => ({
      researchId: row.researchId,
      sources: JSON.parse(String(row.sources)) as string[],
      candidateRef: row.candidateRef,
      summary: row.summary,
      evaluation: row.evaluation && (JSON.parse(String(row.evaluation)) as unknown),
      transfer: row.transfer && (JSON.parse(String(row.transfer)) as unknown),
    }))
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

  const summary: { value: string | null } = { value: null }
  const tools = [
    ...sandboxFileTools(sandbox),
    sandboxCommandTool(sandbox, Math.min(30_000, p.config.commandMs)),
    tool(
      'submit',
      'Publish the edited /work/candidate directory as the candidate Method.',
      SubmitMethodArgs,
      (args, exec) => {
        summary.value = args.summary
        exec.concludeTurn()
        return { submitted: true }
      },
    ),
  ]

  const runId = randomUUID()
  const runStarted = Date.now()
  const deadline = AbortSignal.timeout(p.config.budget.wallMs)
  p.store.createRun({
    id: runId,
    name: `rsi-research:${p.targetRole}`,
    configRef: p.store.putJson(p.config),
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
      assignment: `Target role: ${p.targetRole}\nInspect /method and /trajectories/digests.json, improve /work/candidate${p.targetRole === 'planner' ? ' (edit METHOD.md only; helper files are not mounted for planners)' : ''}, validate any scripts, and call submit({ summary }).`,
      tools,
      signal: p.signal ? AbortSignal.any([p.signal, deadline]) : deadline,
      beforeDispose: () => sandbox.drain(),
    })

    if (!summary.value) throw new Error('Research session ended without calling submit')
    if (!lstatSync(candidateDir).isDirectory()) throw new Error('Expected a candidate directory')
    const edited = readTreeFiles(candidateDir)
    if (!Object.hasOwn(edited, 'METHOD.md')) throw new Error('Missing candidate METHOD.md')
    const nextMd = edited['METHOD.md']
    delete edited['METHOD.md']
    if (p.targetRole === 'planner' && Object.keys(edited).length > 0) {
      throw new Error(`Planner Method supports METHOD.md only; unexpected files: ${Object.keys(edited).join(', ')}`)
    }
    const candidate: MethodBundle =
      p.targetRole === 'planner'
        ? { ...p.baseMethod, planner: nextMd }
        : { ...p.baseMethod, worker: nextMd, workerFiles: edited }
    const candidateRef = p.store.putJson(candidate)
    if (history.some((item) => item.candidateRef === candidateRef)) {
      throw new Error('Repeated research candidate')
    }
    const description = summary.value
    p.store.transact(() => {
      p.store.db
        .prepare('INSERT INTO proposals(researchId,candidateRef,summary) VALUES (?,?,?)')
        .run(runId, candidateRef, description)
      p.store.finishRun(runId, 'completed')
    })
    return { candidate, summary: summary.value, runId }
  } catch (cause) {
    p.store.finishRun(runId, 'error', String(cause))
    throw cause
  } finally {
    rmSync(scratch, { recursive: true, force: true })
  }
}

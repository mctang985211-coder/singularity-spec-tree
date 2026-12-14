import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import type { ToolRunContext } from '@deepseek-ai/dsh-tools'
import { auditCycle } from '../scripts/audit-cycle.mjs'
import { freezeExperiment } from '../scripts/lib/experiment.mjs'
import { runRsiCycle } from '../scripts/rsi-cycle.mjs'
import { buildFailureDigest } from '../src/digest.ts'
import { SpecTreeEngine } from '../src/engine.ts'
import { SessionError, type SessionRequest, type SessionRunner } from '../src/llm.ts'
import {
  dominates,
  paretoFrontier,
  selectFrontierParent,
  selectPromotionCandidate,
  taskBeats,
  taskNoWorse,
  type ParetoCandidateSummary,
  type TaskCandidateScore,
} from '../src/pareto.ts'
import { comparePairedMethodRuns, proposeMethod } from '../src/rsi.ts'
import { type caseDefinition, methodBundle, type MethodBundle, type RunConfig } from '../src/schema.ts'
import { Store } from '../src/store.ts'

const TEST_CONFIG: RunConfig = {
  models: {
    planner: {
      provider: 'mock',
      model: 'mock-planner',
      effort: 'high',
      contextTokens: 128_000,
      outputTokens: 4096,
      toolCalls: 32,
      wallMs: 60_000,
    },
    worker: {
      provider: 'mock',
      model: 'mock-worker',
      effort: 'low',
      contextTokens: 128_000,
      outputTokens: 4096,
      toolCalls: 32,
      wallMs: 60_000,
    },
  },
  budget: { requests: 100, tokens: 1_000_000, wallMs: 120_000 },
  concurrency: 4,
  maxDepth: 3,
  maxFanout: 5,
  maxRevisions: 2,
  maxArtifactBytes: 8 * 1024 * 1024,
  commandMs: 15_000,
  verifyTimeoutMs: 15_000,
  network: false,
  readonly: [],
  env: {},
}

const EMPTY_METHOD: MethodBundle = { planner: '', worker: '', workerFiles: {} }

function makeRef(hexChar: string): `sha256:${string}` {
  return `sha256:${hexChar.repeat(64)}`
}

function makeScore(overrides: Partial<TaskCandidateScore> & Pick<TaskCandidateScore, 'methodRef' | 'taskKey'>): TaskCandidateScore {
  return {
    runId: `run-${overrides.methodRef.slice(-4)}-${overrides.taskKey}`,
    passed: false,
    knownTokens: 1000,
    committedTokens: 1000,
    unknownRequests: 0,
    revisions: 0,
    ...overrides,
  }
}

function makeMockRunner(
  handler: (
    req: SessionRequest,
    call: (name: string, args: Record<string, unknown> | string) => Promise<unknown>,
  ) => Promise<void>,
): SessionRunner {
  return async (req) => {
    const toolMap = new Map(req.tools.map((t) => [t.name, t]))
    const traceEvents: unknown[] = [
      { type: 'system/message', data: { message: { role: 'system', content: [{ type: 'text', text: req.prompt }] } } },
      { type: 'user/message', data: { content: [{ type: 'text', text: req.assignment }] } },
    ]
    let step = 0
    const call = async (name: string, args: Record<string, unknown> | string) => {
      step++
      const def = toolMap.get(name)
      assert.ok(def, `Missing tool ${name}`)
      const callId = `call-${String(step)}`
      traceEvents.push({
        type: 'assistant/message',
        data: {
          message: {
            role: 'assistant',
            content: [
              { type: 'tool-call', id: callId, name, arguments: typeof args === 'string' ? args : JSON.stringify(args) },
            ],
          },
        },
      })
      const execCtx = { signal: req.signal, concludeTurn: () => {} } as unknown as ToolRunContext
      const result = await def.execute(args, execCtx)
      traceEvents.push({
        type: 'tool/result',
        data: { message: { role: 'tool', toolCallId: callId, content: [{ type: 'text', text: JSON.stringify(result) }] } },
      })
      return result
    }
    try {
      await handler(req, call)
    } finally {
      await req.beforeDispose?.()
    }
    return { trace: Buffer.from(traceEvents.map((e) => JSON.stringify(e)).join('\n') + '\n', 'utf8') }
  }
}

void test('1. conservative intervals, Harbor reward tie-breaking, dominance pruning, and specialist retention', () => {
  const m1 = makeRef('1')
  const m2 = makeRef('2')
  const m3 = makeRef('3')
  const m4 = makeRef('4')

  for (const rewards of [[0.1, undefined, 0.9], [0.1, 0.1000000008, 0.1000000016]]) {
    const scores = rewards.map((reward, index) => makeScore({
      methodRef: [m1, m2, m3][index], taskKey: 'A', passed: true, reward,
      knownTokens: 100 * (index + 1), committedTokens: 100 * (index + 1),
    }))
    const { frontier } = paretoFrontier(scores)
    assert.ok(frontier.some((candidate) => candidate.methodRef === m3))
    assert.deepEqual(paretoFrontier(scores.toReversed()).frontier, frontier)
  }

  // Conservative unknown-token interval comparisons
  const exactLow = makeScore({ methodRef: m1, taskKey: 'A', passed: true, knownTokens: 900, committedTokens: 900 })
  const unknownHigh = makeScore({
    methodRef: m2,
    taskKey: 'A',
    passed: true,
    knownTokens: 1000,
    committedTokens: 1200,
    unknownRequests: 1,
  })
  assert.equal(taskBeats(exactLow, unknownHigh), true)
  assert.equal(taskNoWorse(exactLow, unknownHigh), true)
  assert.equal(taskNoWorse(unknownHigh, exactLow), false)

  // Overlapping unknown intervals: neither is provably no-worse
  const overlapA = makeScore({
    methodRef: m1,
    taskKey: 'A',
    passed: true,
    knownTokens: 900,
    committedTokens: 1100,
    unknownRequests: 1,
  })
  const overlapB = makeScore({
    methodRef: m2,
    taskKey: 'A',
    passed: true,
    knownTokens: 1000,
    committedTokens: 1000,
    unknownRequests: 0,
  })
  assert.equal(taskNoWorse(overlapA, overlapB), false)
  assert.equal(taskNoWorse(overlapB, overlapA), false)

  // Equal exact tokens with fewer revisions beats and blocks reverse no-worse
  const lowRev = makeScore({ methodRef: m1, taskKey: 'A', passed: true, knownTokens: 1000, committedTokens: 1000, revisions: 0 })
  const highRev = makeScore({ methodRef: m2, taskKey: 'A', passed: true, knownTokens: 1000, committedTokens: 1000, revisions: 2 })
  assert.equal(taskBeats(lowRev, highRev), true)
  assert.equal(taskNoWorse(lowRev, highRev), true)
  assert.equal(taskNoWorse(highRev, lowRev), false)

  // Harbor scalar reward breaks equal-pass ties even with more tokens; tiny delta <= 1e-9 falls back to tokens
  const highReward = makeScore({ methodRef: m1, taskKey: 'A', passed: true, reward: 0.9, knownTokens: 5000, committedTokens: 5000 })
  const lowReward = makeScore({ methodRef: m2, taskKey: 'A', passed: true, reward: 0.6, knownTokens: 100, committedTokens: 100 })
  assert.equal(taskBeats(highReward, lowReward), true)
  assert.equal(taskNoWorse(lowReward, highReward), false)
  const tiedRewardExpensive = makeScore({ methodRef: m1, taskKey: 'A', passed: true, reward: 0.9, knownTokens: 2000, committedTokens: 2000 })
  const tiedRewardCheap = makeScore({ methodRef: m2, taskKey: 'A', passed: true, reward: 0.9 + 5e-10, knownTokens: 1000, committedTokens: 1000 })
  assert.equal(taskBeats(tiedRewardCheap, tiedRewardExpensive), true)

  // Specialist retention & dominated pruning:
  // M1 wins task A (pass), loses task B (fail, reward 0.2, 1000 tok)
  // M2 loses task A (fail, reward 0.1, 1000 tok), wins task B (pass)
  // M3 loses both (fail, reward 0.0, 2000 tok) -> strictly dominated by both M1 and M2!
  // M4 ties M1 on A (pass, 1000 tok) and loses B worse than M1 -> elite on A, retained per GEPA elite rule!
  const scores: TaskCandidateScore[] = [
    makeScore({ methodRef: m1, taskKey: 'A', passed: true, reward: 1.0, knownTokens: 1000, committedTokens: 1000 }),
    makeScore({ methodRef: m1, taskKey: 'B', passed: false, reward: 0.2, knownTokens: 1000, committedTokens: 1000 }),
    makeScore({ methodRef: m2, taskKey: 'A', passed: false, reward: 0.1, knownTokens: 1000, committedTokens: 1000 }),
    makeScore({ methodRef: m2, taskKey: 'B', passed: true, reward: 1.0, knownTokens: 1000, committedTokens: 1000 }),
    makeScore({ methodRef: m3, taskKey: 'A', passed: false, reward: 0.0, knownTokens: 2000, committedTokens: 2000 }),
    makeScore({ methodRef: m3, taskKey: 'B', passed: false, reward: 0.0, knownTokens: 2000, committedTokens: 2000 }),
  ]
  const res = paretoFrontier(scores)
  assert.deepEqual(res.frontier.map((c) => c.methodRef).sort(), [m1, m2].sort())
  assert.deepEqual(res.dominated.map((c) => c.methodRef), [m3])
  assert.deepEqual(res.eliteByTask, { A: [m1], B: [m2] })

  const byRef = new Map(res.frontier.map((c) => [c.methodRef, c]))
  const s1 = byRef.get(m1)
  const s2 = byRef.get(m2)
  const s3 = res.dominated[0]
  assert.ok(s1 && s2 && s3)
  assert.equal(dominates(s1, s2, ['A', 'B']), false)
  assert.equal(dominates(s2, s1, ['A', 'B']), false)
  assert.equal(dominates(s1, s3, ['A', 'B']), true)
  assert.equal(dominates(s2, s3, ['A', 'B']), true)

  // Tied elite on one task survives even when dominated overall
  const withCoElite = paretoFrontier([
    ...scores,
    makeScore({ methodRef: m4, taskKey: 'A', passed: true, reward: 1.0, knownTokens: 1000, committedTokens: 1000 }),
    makeScore({ methodRef: m4, taskKey: 'B', passed: false, reward: 0.0, knownTokens: 1500, committedTokens: 1500 }),
  ])
  assert.equal(withCoElite.frontier.some((c) => c.methodRef === m4), true)
  assert.deepEqual(withCoElite.eliteByTask.A, [m1, m4])

  // Fail-closed on conflicting duplicate (methodRef, taskKey)
  assert.throws(
    () =>
      paretoFrontier([
        makeScore({ methodRef: m1, taskKey: 'A', passed: true }),
        makeScore({ methodRef: m1, taskKey: 'A', passed: false }),
      ]),
    /Conflicting score/,
  )
})

void test('2. selectFrontierParent rotates elites deterministically and selectPromotionCandidate picks best non-baseline', () => {
  const base = makeRef('0')
  const mA = makeRef('a')
  const mB = makeRef('b')
  const mC = makeRef('c')

  const makeSummary = (
    methodRef: string,
    eliteTasks: string[],
    passed: number,
    meanReward: number | undefined,
    committedTokens: number,
    revisions = 0,
  ): ParetoCandidateSummary => ({
    methodRef,
    tasksEvaluated: 3,
    passed,
    ...(meanReward !== undefined ? { meanReward } : {}),
    knownTokens: committedTokens,
    committedTokens,
    unknownRequests: 0,
    revisions,
    eliteTasks,
    scoresByTask: {},
  })

  const front = [
    makeSummary(mB, ['t2'], 2, 0.7, 2000),
    makeSummary(mA, ['t1', 't3'], 2, 0.8, 3000),
    makeSummary(mC, ['t4'], 1, 0.9, 1000),
  ]

  // Weighted rotation visits all distinct frontier members before repeating higher-weight mA
  assert.equal(selectFrontierParent(front, 0).methodRef, mA)
  assert.equal(selectFrontierParent(front, 1).methodRef, mB)
  assert.equal(selectFrontierParent(front, 2).methodRef, mC)
  assert.equal(selectFrontierParent(front, 3).methodRef, mA)
  assert.equal(selectFrontierParent(front, 4).methodRef, mA)
  assert.throws(() => selectFrontierParent([], 0), /empty/)
  assert.throws(() => selectFrontierParent(front, -1), /Invalid/)

  // Baseline-only frontier returns null for promotion
  assert.equal(selectPromotionCandidate([makeSummary(base, ['t1'], 1, 1.0, 500)], base), null)

  // Promotion picks highest passed, then meanReward, then lowest committedTokens/revisions, excluding baseline
  const baselineBest = makeSummary(base, ['t1'], 3, 1.0, 100)
  const candPass2HighReward = makeSummary(mA, ['t2'], 2, 0.85, 4000)
  const candPass2LowReward = makeSummary(mB, ['t3'], 2, 0.7, 1000)
  const candPass1 = makeSummary(mC, ['t4'], 1, 1.0, 500)
  assert.equal(
    selectPromotionCandidate([baselineBest, candPass1, candPass2LowReward, candPass2HighReward], base)?.methodRef,
    mA,
  )

  const tieA = makeSummary(mA, ['t1'], 2, 0.8, 1500, 1)
  const tieB = makeSummary(mB, ['t2'], 2, 0.8, 1500, 0)
  assert.equal(selectPromotionCandidate([tieA, tieB], base)?.methodRef, mB)
})

void test('3. proposeMethod mounts /trajectories/frontier.json with cross-lineage history.json and zero private oracle leakage', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'pareto-propose-'))
  const store = new Store(dir)
  t.after(() => {
    store.close()
    rmSync(dir, { recursive: true, force: true })
  })

  const secretStdout = 'TOP_SECRET_ORACLE_STDOUT_42'
  const secretStderr = 'TOP_SECRET_ORACLE_STDERR_99'
  const m0: MethodBundle = { planner: '', worker: 'baseline rule', workerFiles: {} }
  const m0Ref = store.putJson(m0)

  const runWithMethod = async (method: MethodBundle, answer: string, input = 'x') => {
    const res = await new SpecTreeEngine({
      store,
      config: TEST_CONFIG,
      method,
      runner: makeMockRunner(async (req, call) => {
        if (req.role === 'planner-expand') {
          await call('commit_leaf', { rationale: 'leaf' })
          return
        }
        await call('write_file', { path: '/work/answer.txt', content: answer })
        await call('submit', { handoffNote: 'submitted' })
      }),
    }).run({
      name: 'harbor-secret-test',
      goal: 'Write /work/answer.txt',
      outputs: ['answer.txt'],
      inputsRef: store.putTextFiles('artifact', { 'in.txt': input }),
      rootFeedback: 'private',
      rootVerifier: {
        command: ['/bin/sh', '/verifier/check.sh'],
        files: {
          'check.sh': [
            '#!/bin/sh',
            `echo "${secretStdout}"`,
            `echo "${secretStderr}" >&2`,
            'score=0.25',
            'if [ "$(cat /candidate/answer.txt)" = partial ]; then score=0.75; fi',
            'if [ "$(cat /candidate/answer.txt)" = full ]; then score=1; fi',
            'printf \'{"reward": %s}\\n\' "$score" > /logs/verifier/reward.json',
            'if [ "$score" = 1 ] || [ "$(cat /candidate/answer.txt)" = accepted ]; then exit 0; fi',
            'exit 10',
          ].join('\n'),
        },
        timeoutMs: 10_000,
      },
    })
    return res
  }

  const run0 = await runWithMethod(m0, 'bad')
  const digest0 = buildFailureDigest(store, run0.runId)
  assert.deepEqual(digest0.nodes.find((n) => n.key === 'root')?.receipt, { passed: false, reward: 0.25 })
  assert.equal(JSON.stringify(digest0).includes(secretStdout), false)
  assert.equal(JSON.stringify(digest0).includes(secretStderr), false)

  // Generation 1 from M0 -> creates M1 in proposals table
  const prop1 = await proposeMethod({
    store,
    config: TEST_CONFIG,
    baseMethod: m0,
    runIds: [run0.runId],
    targetRole: 'worker',
    runner: makeMockRunner(async (_req, call) => {
      await call('write_file', { path: '/work/candidate/METHOD.md', content: 'specialist M1' })
      await call('submit', { summary: 'M1 proposal' })
    }),
  })
  const m1Ref = store.putJson(prop1.candidate)
  const run1 = await runWithMethod(prop1.candidate, 'partial')
  const unrelated = await runWithMethod(m0, 'bad', 'unrelated input')
  await proposeMethod({
    store, config: TEST_CONFIG, baseMethod: m0, runIds: [unrelated.runId], targetRole: 'worker',
    runner: makeMockRunner(async (_req, call) => {
      await call('submit', { summary: 'UNRELATED_PROPOSAL' })
    }),
  })

  const frontierState = paretoFrontier([
    makeScore({ methodRef: m0Ref, taskKey: 't1', runId: run0.runId, passed: false, reward: 99 }),
    makeScore({ methodRef: m1Ref, taskKey: 't1', runId: run1.runId, passed: false, reward: 0.75 }),
  ])
  const bothFrontier: ParetoCandidateSummary[] = [
    ...frontierState.frontier,
    ...frontierState.dominated,
  ]

  let seenFrontierRaw = ''
  let seenHistoryRaw = ''
  let seenDigestsRaw = ''
  const prop2 = await proposeMethod({
    store,
    config: TEST_CONFIG,
    baseMethod: prop1.candidate,
    runIds: [run1.runId],
    targetRole: 'worker',
    frontier: bothFrontier,
    runner: makeMockRunner(async (req, call) => {
      assert.match(req.assignment, /"targetHotspots"/)
      assert.doesNotMatch(req.assignment, /TOP_SECRET_ORACLE/)
      const f = (await call('read_file', { path: '/trajectories/frontier.json' })) as { text: string }
      const h = (await call('read_file', { path: '/trajectories/history.json' })) as { text: string }
      const d = (await call('read_file', { path: '/trajectories/digests.json' })) as { text: string }
      seenFrontierRaw = f.text
      seenHistoryRaw = h.text
      seenDigestsRaw = d.text
      await call('write_file', { path: '/work/candidate/METHOD.md', content: 'specialist M2' })
      await call('submit', { summary: 'M2 proposal' })
    }),
  })

  assert.ok(prop2.candidate.worker.includes('specialist M2'))
  const parsedFrontier = JSON.parse(seenFrontierRaw) as Record<string, unknown>[]
  assert.equal(parsedFrontier.length, 2)
  assert.equal('scoresByTask' in parsedFrontier[0], false)
  assert.equal('meanReward' in parsedFrontier[0], true)
  assert.equal(parsedFrontier.find((item) => item.methodRef === m0Ref)?.meanReward, 0.25)
  assert.doesNotMatch(seenHistoryRaw, /UNRELATED_PROPOSAL/)
  for (const raw of [seenFrontierRaw, seenHistoryRaw, seenDigestsRaw]) {
    assert.equal(raw.includes(secretStdout), false)
    assert.equal(raw.includes(secretStderr), false)
    assert.equal(raw.includes('executionError'), false)
  }

  // Cross-lineage history includes proposal created from M0 when proposing from M1
  const parsedHistory = JSON.parse(seenHistoryRaw) as { baseMethodRef: string; candidateRef: string }[]
  assert.equal(parsedHistory.length, 1)
  assert.equal(parsedHistory[0].baseMethodRef, m0Ref)
  assert.equal(parsedHistory[0].candidateRef, m1Ref)
  const full = await runWithMethod(m0, 'full')
  const reduced = await runWithMethod(prop1.candidate, 'accepted')
  const compared = comparePairedMethodRuns([{
    baseline: { store, runId: full.runId }, candidate: { store, runId: reduced.runId },
  }])
  assert.equal(compared.promote, false)
  assert.match(compared.reason, /reward regressed/)
})

void test('4. end-to-end frozen multi-task 2-gen Pareto RSI cycle passes heldOut, followUp, and audit-cycle.mjs', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'pareto-e2e-'))
  t.after(() => {
    rmSync(dir, { recursive: true, force: true })
  })

  const tasksDir = join(dir, 'tasks')
  const liveDir = join(dir, 'live')
  const baseSmoke = JSON.parse(readFileSync(join(process.cwd(), 'cases/smoke-sum/case.json'), 'utf8')) as ReturnType<
    typeof caseDefinition.parse
  >

  // Two dev tasks (dev-a, dev-b), two heldOut tasks (h1, h2), one followUp task (xfer):
  // - Mode A ('sum'): answer = sum(numbers)
  // - Mode B ('prod'): answer = product(numbers)
  // - Baseline M0 outputs '0' (fails dev-a with reward=0.0, fails dev-b with reward=0.0)
  // - Gen 0 proposes M1 ('RULE_A'): passes dev-a (reward=1.0), fails dev-b (reward=0.0) -> M1 survives on frontier alongside co-elite M0
  // - Gen 1 rotates parent to M0 and sees M1 in cross-lineage history.json, proposes M2 ('RULE_A + RULE_B'):
  //   passes dev-a (reward=0.8) AND dev-b (reward=1.0) -> M0 is dominated & pruned; BOTH M1 (elite on dev-a) and M2 (elite on dev-b) remain on frontier!
  // - selectPromotionCandidate selects M2 (2 passes > 1 pass), which passes h1, h2, and xfer!
  const defs = [
    { family: 'dev-a', kind: 'sum', nums: [2, 3], expected: 5 },
    { family: 'dev-b', kind: 'prod', nums: [2, 3], expected: 6 },
    { family: 'h1', kind: 'sum', nums: [4, 5], expected: 9 },
    { family: 'h2', kind: 'prod', nums: [4, 5], expected: 20 },
    { family: 'xfer', kind: 'prod', nums: [3, 7], expected: 21 },
  ]

  for (const item of defs) {
    const tDir = join(tasksDir, item.family)
    const inDir = join(tDir, 'inputs')
    const vDir = join(tDir, 'verifier')
    mkdirSync(inDir, { recursive: true })
    mkdirSync(vDir, { recursive: true })
    const spec = structuredClone(baseSmoke)
    spec.name = item.family
    spec.goal = `Compute ${item.kind} of numbers.json into answer.txt`
    spec.outputs = ['answer.txt', 'quality.txt']
    spec.config = { ...TEST_CONFIG }
    spec.method = methodBundle.parse(EMPTY_METHOD)
    spec.inputsDir = 'inputs'
    spec.verifier.dir = 'verifier'
    spec.verifier.command = ['/runtime/python3', '/verifier/verify.py']
    writeFileSync(join(inDir, 'numbers.json'), JSON.stringify(item.nums))
    writeFileSync(join(inDir, 'mode.txt'), item.kind)
    writeFileSync(
      join(vDir, 'verify.py'),
      [
        'import json, pathlib, sys',
        `expected = ${String(item.expected)}`,
        'ans = pathlib.Path("/candidate/answer.txt").read_text().strip()',
        'ver = pathlib.Path("/candidate/quality.txt").read_text().strip()',
        'if ans == str(expected):',
        '  reward = 0.8 if ver == "combo" else 1.0',
        `  if "${item.kind}" == "prod": reward = 1.0`,
        '  pathlib.Path("/logs/verifier/reward.json").write_text(json.dumps({"reward": reward}))',
        '  sys.exit(0)',
        'pathlib.Path("/logs/verifier/reward.json").write_text(json.dumps({"reward": 0.0}))',
        'sys.exit(10)',
      ].join('\n'),
    )
    writeFileSync(join(tDir, 'case.json'), JSON.stringify(spec))
  }

  const protocolPath = join(tasksDir, 'protocol.json')
  writeFileSync(
    protocolPath,
    JSON.stringify({
      role: 'worker',
      generations: 2,
      development: [
        { family: 'dev-a', file: 'dev-a/case.json' },
        { family: 'dev-b', file: 'dev-b/case.json' },
      ],
      heldOut: [
        { family: 'h1', file: 'h1/case.json' },
        { family: 'h2', file: 'h2/case.json' },
      ],
      followUp: { family: 'xfer', file: 'xfer/case.json' },
    }),
  )

  let researchGen = 0
  const runner = makeMockRunner(async (req, call) => {
    if (req.role === 'research') {
      const frontierRes = (await call('read_file', { path: '/trajectories/frontier.json' })) as { text: string }
      const historyRes = (await call('read_file', { path: '/trajectories/history.json' })) as { text: string }
      const frontier = JSON.parse(frontierRes.text) as unknown[]
      const history = JSON.parse(historyRes.text) as unknown[]
      researchGen++
      if (researchGen === 1) {
        assert.equal(frontier.length, 1)
        assert.equal(history.length, 0)
        await call('write_file', { path: '/work/candidate/METHOD.md', content: 'RULE_A: compute exact sum' })
        await call('submit', { summary: 'Gen 1 specialist for sum tasks' })
      } else {
        assert.equal(history.length, 1)
        await call('write_file', {
          path: '/work/candidate/METHOD.md',
          content: 'RULE_A + RULE_B: handle both sum and prod',
        })
        await call('submit', { summary: 'Gen 2 generalist for sum and prod' })
      }
      return
    }
    if (req.role === 'planner-expand') {
      await call('commit_leaf', { rationale: 'leaf' })
      return
    }
    assert.equal(req.role, 'worker-leaf')
    const mode = ((await call('read_file', { path: '/input/mode.txt' })) as { text: string }).text.trim()
    const nums = JSON.parse(
      ((await call('read_file', { path: '/input/numbers.json' })) as { text: string }).text,
    ) as number[]
    const hasSum = req.assignment.includes('RULE_A')
    const hasProd = req.assignment.includes('RULE_B')
    let ans = 0
    if (mode === 'sum' && hasSum) ans = nums.reduce((a, b) => a + b, 0)
    if (mode === 'prod' && hasProd) ans = nums.reduce((a, b) => a * b, 1)
    await call('write_file', { path: '/work/quality.txt', content: hasSum && hasProd ? 'combo' : 'single' })
    await call('write_file', { path: '/work/answer.txt', content: String(ans) })
    await call('submit', { handoffNote: 'done' })
  })

  const outcome = await runRsiCycle(protocolPath, liveDir, { runner })
  assert.equal(outcome.status, 'confirmed')

  // Verify frontier.json retains both specialists (M1 elite on dev-a, M2 elite on dev-b) and prunes M0
  const frontierDoc = JSON.parse(readFileSync(join(liveDir, 'frontier.json'), 'utf8')) as {
    generations: { generation: number; parentRef: string; frontierRefs: string[]; candidateRef: string }[]
    frontier: ParetoCandidateSummary[]
    dominated: ParetoCandidateSummary[]
    eliteByTask: Record<string, string[]>
  }
  assert.equal(frontierDoc.generations.length, 2)
  const m1Ref = frontierDoc.generations[0].candidateRef
  const m2Ref = frontierDoc.generations[1].candidateRef
  assert.equal(frontierDoc.generations[0].frontierRefs.includes(m1Ref), true)
  assert.equal(outcome.activeRef, m2Ref)
  assert.deepEqual(frontierDoc.frontier.map((c) => c.methodRef).sort(), [m1Ref, m2Ref].sort())
  assert.equal(frontierDoc.dominated.length, 1)
  assert.deepEqual(frontierDoc.eliteByTask, { 'dev-a': [m1Ref], 'dev-b': [m2Ref] })

  const audited = auditCycle(liveDir)
  assert.equal(audited.status, 'confirmed')
  assert.equal(audited.activeRef, m2Ref)
  assert.equal(audited.records.length, 12) // 2 base dev + 2*2 gen dev + 4 heldOut + 2 followUp

  const cliAudit = spawnSync(process.execPath, ['scripts/audit-cycle.mjs', liveDir], { encoding: 'utf8' })
  assert.equal(cliAudit.status, 0, cliAudit.stderr)
  const plan = JSON.parse(readFileSync(protocolPath, 'utf8')) as Record<string, unknown>
  const nextProtocol = join(tasksDir, 'next.json')
  writeFileSync(nextProtocol, JSON.stringify({ ...plan, method: '../live/active-method.json' }))
  assert.ok(freezeExperiment(nextProtocol).tasks.every((task) => task.spec.method.worker.includes('RULE_B')))
  writeFileSync(join(liveDir, 'active-method.json'), JSON.stringify(EMPTY_METHOD))
  assert.throws(() => auditCycle(liveDir), /Published Method differs/)
  writeFileSync(join(liveDir, 'frontier-input-1.json'), '[]')
  await assert.rejects(runRsiCycle(protocolPath, liveDir, { runner }), /Frontier input mismatch/)
})

void test('5. multi-task cycle with no non-baseline survivor rejects cleanly and single-task fast path skips extra dev runs', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'pareto-branches-'))
  t.after(() => {
    rmSync(dir, { recursive: true, force: true })
  })

  const tasksDir = join(dir, 'tasks')
  const baseSmoke = JSON.parse(readFileSync(join(process.cwd(), 'cases/smoke-sum/case.json'), 'utf8')) as ReturnType<
    typeof caseDefinition.parse
  >
  const items = [
    { family: 'd1', nums: [1, 2], sum: 3 },
    { family: 'd2', nums: [2, 3], sum: 5 },
    { family: 'h1', nums: [3, 4], sum: 7 },
    { family: 'h2', nums: [4, 5], sum: 9 },
    { family: 'xf', nums: [5, 6], sum: 11 },
  ]
  for (const item of items) {
    const tDir = join(tasksDir, item.family)
    const inDir = join(tDir, 'inputs')
    const vDir = join(tDir, 'verifier')
    mkdirSync(inDir, { recursive: true })
    mkdirSync(vDir, { recursive: true })
    const spec = structuredClone(baseSmoke)
    spec.name = item.family
    spec.config = { ...TEST_CONFIG }
    spec.method = methodBundle.parse(EMPTY_METHOD)
    spec.inputsDir = 'inputs'
    spec.verifier.dir = 'verifier'
    spec.verifier.command = ['/runtime/python3', '/verifier/verify.py']
    writeFileSync(join(inDir, 'numbers.json'), JSON.stringify(item.nums))
    writeFileSync(
      join(vDir, 'verify.py'),
      [
        'import json, pathlib, sys',
        `expected = ${String(item.sum)}`,
        'ans = pathlib.Path("/candidate/answer.txt").read_text().strip()',
        'if ans == str(expected):',
        '  pathlib.Path("/logs/verifier/reward.json").write_text(json.dumps({"reward": 1.0}))',
        '  sys.exit(0)',
        'reward = 0.5 if ans == "half" else 0.0',
        'pathlib.Path("/logs/verifier/reward.json").write_text(json.dumps({"reward": reward}))',
        'sys.exit(10)',
      ].join('\n'),
    )
    writeFileSync(join(tDir, 'case.json'), JSON.stringify(spec))
  }

  // A dominated proposal is visible to the next researcher, and retrying it costs no extra trials.
  const noSurvProto = join(tasksDir, 'no-survivor.json')
  writeFileSync(
    noSurvProto,
    JSON.stringify({
      role: 'worker',
      generations: 2,
      development: [
        { family: 'd1', file: 'd1/case.json' },
        { family: 'd2', file: 'd2/case.json' },
      ],
      heldOut: [
        { family: 'h1', file: 'h1/case.json' },
        { family: 'h2', file: 'h2/case.json' },
      ],
      followUp: { family: 'xf', file: 'xf/case.json' },
    }),
  )
  const noSurvDir = join(dir, 'live-reject')
  let proposals = 0
  const rejectRunner = makeMockRunner(async (req, call) => {
    if (req.role === 'research') {
      if (++proposals === 2) {
        const context = await call('read_file', { path: '/trajectories/frontier.json' }) as { text: string }
        assert.match(context.text, /"status": "dominated"/)
        assert.match(context.text, /WORSE_RULE/)
      }
      await call('write_file', { path: '/work/candidate/METHOD.md', content: 'WORSE_RULE' })
      await call('submit', { summary: 'Worse candidate' })
      return
    }
    if (req.role === 'planner-expand') {
      await call('commit_leaf', { rationale: 'leaf' })
      return
    }
    const content = req.assignment.includes('WORSE_RULE') ? '0' : 'half'
    await call('write_file', { path: '/work/answer.txt', content })
    await call('submit', { handoffNote: 'done' })
  })
  const rejectOutcome = await runRsiCycle(noSurvProto, noSurvDir, { runner: rejectRunner })
  assert.equal(rejectOutcome.status, 'rejected')
  assert.equal(proposals, 2)
  assert.deepEqual(JSON.parse(readFileSync(join(noSurvDir, 'active-method.json'), 'utf8')), EMPTY_METHOD)
  const rejectDecision = JSON.parse(readFileSync(join(noSurvDir, 'decision.json'), 'utf8')) as {
    status: string
    promote: boolean
    reason: string
  }
  assert.deepEqual(rejectDecision, {
    status: 'rejected',
    promote: false,
    reason: 'No non-baseline candidate survived on the development Pareto frontier',
  })
  assert.equal(auditCycle(noSurvDir).status, 'rejected')

  // Case B: single-task 1-gen fast path (zero extra dev evaluations)
  const fastProto = join(tasksDir, 'fast.json')
  writeFileSync(
    fastProto,
    JSON.stringify({
      role: 'worker',
      development: { family: 'd1', file: 'd1/case.json' },
      heldOut: [
        { family: 'h1', file: 'h1/case.json' },
        { family: 'h2', file: 'h2/case.json' },
      ],
      followUp: { family: 'xf', file: 'xf/case.json' },
    }),
  )
  const fastDir = join(dir, 'live-fast')
  const fastRunner = makeMockRunner(async (req, call) => {
    if (req.role === 'research') {
      await call('write_file', { path: '/work/candidate/METHOD.md', content: 'SOLVE_SUM' })
      await call('submit', { summary: 'Solve exact sum' })
      return
    }
    if (req.role === 'planner-expand') {
      await call('commit_leaf', { rationale: 'leaf' })
      return
    }
    const nums = JSON.parse(
      ((await call('read_file', { path: '/input/numbers.json' })) as { text: string }).text,
    ) as number[]
    const ans = req.assignment.includes('SOLVE_SUM') ? String(nums.reduce((a, b) => a + b, 0)) : '0'
    await call('write_file', { path: '/work/answer.txt', content: ans })
    await call('submit', { handoffNote: 'done' })
  })
  let interruptedRunId = ''
  await assert.rejects(runRsiCycle(fastProto, fastDir, {
    runner: (req: SessionRequest) => {
      interruptedRunId = req.runId
      throw new SessionError([new Error('simulated interruption')], Buffer.from('{"type":"user/message","data":{"content":[{"type":"text","text":"task"}]}}\n'))
    },
  }), /development execution failed/)
  const fastOutcome = await runRsiCycle(fastProto, fastDir, { runner: fastRunner })
  const development = JSON.parse(readFileSync(join(fastDir, 'development.json'), 'utf8')) as { runId: string }
  assert.equal(development.runId, interruptedRunId)
  assert.equal(fastOutcome.status, 'confirmed')
  const fastAudit = auditCycle(fastDir)
  assert.equal(fastAudit.records.length, 7) // 1 dev + 4 heldOut + 2 followUp (zero extra dev runs!)
})

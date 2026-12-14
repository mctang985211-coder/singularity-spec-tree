import assert from 'node:assert/strict'
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import type { ToolRunContext } from '@deepseek-ai/dsh-tools'
import { auditCycle } from '../scripts/audit-cycle.mjs'
import { failureKind, fingerprint } from '../scripts/evidence.mjs'
import { decide, freezeExperiment } from '../scripts/lib/experiment.mjs'
import { freeze, publish, schedule } from '../scripts/paired.mjs'
import { report, summarize } from '../scripts/report.mjs'
import { contribution, partitionFeedback } from '../src/contribution.ts'
import { SpecTreeEngine } from '../src/engine.ts'
import { readVerifierFiles } from '../src/inputs.ts'
import type { SessionRequest, SessionRunner } from '../src/llm.ts'
import { buildFailureDigest, proposeMethod } from '../src/rsi.ts'
import { type caseDefinition, methodBundle, type MethodBundle, type RunConfig } from '../src/schema.ts'
import { Store } from '../src/store.ts'
import { submitChild } from './submit.ts'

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

function pyVerifier(body: string) {
  return { command: ['/runtime/python3', '/verifier/verify.py'], files: { 'verify.py': body }, timeoutMs: 10_000 }
}

function childKeyFromAssignment(assignment: string): string {
  const head = assignment.split('Upstream contracts')[0] ?? assignment
  const match = /"key": "([^"]+)"/.exec(head)
  assert.ok(match, `Missing child key in assignment:\n${assignment}`)
  return match[1]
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

void test('paired protocol freezes offline cases cleanly and divides batchBudget evenly', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'paired-'))
  const store = new Store(dir)
  t.after(() => {
    store.close()
    rmSync(dir, { recursive: true, force: true })
  })
  const { tasks, plan } = freeze('cases/paired.json', store, 'https://example.org/v1')
  assert.equal(plan.length, 8)
  assert.equal(tasks[0].spec.config.models.worker.model, 'deepseek-v4.1-flash-1017')

  const file = join(dir, 'protocol.json')
  writeFileSync(
    file,
    JSON.stringify({
      rounds: 2,
      method: join(process.cwd(), 'cases/research-method.json'),
      batchBudget: { requests: 503, tokens: 200_000_003, wallMs: 86_400_000 },
      tasks: [{ family: 'sum', file: join(process.cwd(), 'cases/smoke-sum/case.json') }],
    }),
  )
  const batch = freeze(file, store, 'https://example.org/v1')
  assert.equal(batch.plan.length, 4)
  assert.deepEqual(batch.tasks[0].spec.config.budget, {
    requests: 125,
    tokens: 50_000_000,
    wallMs: 86_400_000,
  })

  const customCase = join(dir, 'external-case.json')
  const baseCase = JSON.parse(readFileSync(join(process.cwd(), 'cases/smoke-sum/case.json'), 'utf8')) as {
    config: { readonly: { source: string; target: string }[] }
    inputsDir: string
    verifier: { dir: string }
  }
  baseCase.config.readonly = [{ source: '/tmp', target: '/ext' }]
  baseCase.inputsDir = join(process.cwd(), 'cases/smoke-sum/inputs')
  baseCase.verifier.dir = join(process.cwd(), 'cases/smoke-sum/verifier')
  writeFileSync(customCase, JSON.stringify(baseCase))
  const extProto = join(dir, 'ext-protocol.json')
  writeFileSync(
    extProto,
    JSON.stringify({
      rounds: 1,
      method: join(process.cwd(), 'cases/research-method.json'),
      tasks: [{ family: 'ext', file: customCase }],
    }),
  )
  assert.throws(() => freeze(extProto, store, 'https://example.org/v1'), /Require offline private tasks/)

  const allowedDir = join(dir, 'readonly-mount')
  mkdirSync(allowedDir)
  writeFileSync(join(allowedDir, 'data.txt'), 'ok')
  baseCase.config.readonly = [{ source: allowedDir, target: '/ext' }]
  writeFileSync(customCase, JSON.stringify(baseCase))
  const allowedProto = join(dir, 'allowed-ext-protocol.json')
  writeFileSync(
    allowedProto,
    JSON.stringify({
      rounds: 1,
      method: join(process.cwd(), 'cases/research-method.json'),
      readonly: [{ source: allowedDir, target: '/ext' }],
      tasks: [{ family: 'ext', file: customCase }],
    }),
  )
  const frozenExt = freeze(allowedProto, store, 'https://example.org/v1')
  assert.equal(frozenExt.readonly.length, 1)
  assert.match(frozenExt.readonly[0].digest, /^sha256:/)
  writeFileSync(join(allowedDir, 'data.txt'), 'no')
  assert.notEqual(freeze(allowedProto, store, 'https://example.org/v1').readonly[0].digest, frozenExt.readonly[0].digest)

  // Non-UTF-8 verifier files must be rejected via readVerifierFiles
  const badVerDir = join(dir, 'bad-verifier')
  mkdirSync(badVerDir)
  writeFileSync(join(badVerDir, 'verify.py'), Buffer.from([0xff, 0xfe, 0x00]))
  baseCase.config.readonly = []
  baseCase.verifier.dir = badVerDir
  const badVerCase = join(dir, 'bad-ver-case.json')
  writeFileSync(badVerCase, JSON.stringify(baseCase))
  const badVerProto = join(dir, 'bad-ver-protocol.json')
  writeFileSync(
    badVerProto,
    JSON.stringify({
      rounds: 1,
      method: join(process.cwd(), 'cases/research-method.json'),
      tasks: [{ family: 'badver', file: badVerCase }],
    }),
  )
  assert.throws(() => freeze(badVerProto, store, 'https://example.org/v1'), /Root verifier file must be UTF-8 text/)
})

void test('balance order across families and repeat in reverse order', () => {
  const plan = schedule([{ family: 'a' }, { family: 'b' }], 2)
  assert.deepEqual(
    plan.map((arm) => arm.mode),
    ['spec-tree', 'leaf-only', 'leaf-only', 'spec-tree', 'leaf-only', 'spec-tree', 'spec-tree', 'leaf-only'],
  )
})

void test('paired deltas follow the tree, omit unknown costs and reject missing arms', () => {
  const leaf = {
    family: 'a',
    round: 1,
    mode: 'leaf-only',
    verdict: 'fail',
    elapsedMs: 10,
    usage: { knownTokens: 10, unknownRequests: 0 },
  }
  const tree = {
    ...leaf,
    mode: 'spec-tree',
    verdict: 'pass',
    elapsedMs: 20,
    usage: { knownTokens: 7, unknownRequests: 0 },
    metrics: {
      mutationChecks: 4,
      mutationAccepted: 1,
      mutationRejected: 3,
      dualReplayRepairs: 1,
      specConflicts: 1,
      reopenChild: 0,
      reopenUpstream: 0,
      requestSplit: 0,
      rootRejects: 1,
      rootRecoveries: 1,
    },
  }
  const result = summarize([leaf, tree])
  assert.equal(result.wins, 1)
  assert.equal(result.pairs[0].tokenDelta, -3)
  assert.equal(result.pairs[0].elapsedDeltaMs, 10)
  assert.equal(result.mutationCatchRate, 0.75)
  assert.equal(result.dualReplayRepairs, 1)
  assert.equal(result.rootRecoveryRate, 1)
  tree.usage.unknownRequests = 1
  assert.equal(summarize([tree, leaf]).pairs[0].tokenDelta, null)
  assert.throws(() => summarize([leaf]), /Unmatched/)
})

void test('provider refusal, transport and verifier execution have separate outcomes', () => {
  assert.equal(failureKind('', [{ status: 402 }]), 'provider-quota')
  assert.equal(failureKind('', [{ status: 503 }]), 'transport')
  assert.equal(failureKind('Role incomplete', [{ status: 503 }, { status: 200 }]), 'execution-error')
  assert.equal(failureKind('Run budget exhausted', []), 'budget')
  assert.equal(failureKind('Root verifier execution failed: timeout', []), 'verifier-error')
})

void test('contribution tracks shellReads & fullReads, partitionFeedback sums subtrees, and digest builds toolSummary', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'contrib-'))
  const store = new Store(dir)
  t.after(() => {
    store.close()
    rmSync(dir, { recursive: true, force: true })
  })

  const runner = makeMockRunner(async (req, call) => {
    const node = store.getNode(req.nodeId)
    if (req.role === 'planner-expand' && node.key === 'root') {
      await call('commit_partition', {
        rationale: 'Two independent components read via file & shell',
        interfaces: {},
        children: [
          { key: 'alpha', goal: 'write a.txt', outputs: ['a.txt'], dependsOn: [] },
          { key: 'beta', goal: 'write b.txt', outputs: ['b.txt'], dependsOn: [] },
        ],
      })
    } else if (req.role === 'planner-verifier') {
      const k = childKeyFromAssignment(req.assignment)
      const f = k === 'alpha' ? 'a.txt' : 'b.txt'
      await call(
        'commit_verifier',
        pyVerifier(
          `import pathlib, sys\np = pathlib.Path("/candidate/${f}")\nif not p.is_file() or p.read_text().strip() != "${k}": sys.exit(10)\n`,
        ),
      )
    } else if (req.role === 'planner-expand') {
      await call('commit_leaf', { rationale: 'leaf' })
    } else if (req.role === 'worker-leaf') {
      const f = node.outputs[0]
      await call('write_file', { path: `/work/${f}`, content: `${node.key}\n` })
      await submitChild(call, f, `${node.key} ok`)
    } else if (req.role === 'worker-integrate') {
      const a = (await call('read_file', { path: '/children/alpha/a.txt' })) as { text: string }
      const cmdFail = (await call('run_command', { argv: ['/bin/sh', '-c', 'exit 2'] })) as {
        exitCode: number
      }
      assert.equal(cmdFail.exitCode, 2)
      await call('run_command', {
        argv: ['/bin/sh', '-c', `cat /children/beta/b.txt > /work/b_copy.txt && echo "${a.text.trim()}" > /work/a_copy.txt`],
      })
      await call('write_file', { path: '/work/out.txt', content: 'alpha+beta\n' })
      await call('submit', { handoffNote: 'combined via read_file + shell' })
    }
  })

  const engine = new SpecTreeEngine({ store, runner, config: TEST_CONFIG, method: EMPTY_METHOD })
  const res = await engine.run({
    name: 'shell-read-test',
    goal: 'Deliver out.txt combining alpha and beta',
    outputs: ['out.txt'],
    inputsRef: store.putTextFiles('artifact', {}),
    rootFeedback: 'private',
    rootVerifier: pyVerifier('import pathlib\nassert pathlib.Path("/candidate/out.txt").read_text().strip() == "alpha+beta"\n'),
  })
  assert.equal(res.verdict, 'pass', res.error ?? undefined)

  const deliveries = contribution(store, res.nodes)
  const alphaDelivery = deliveries.find((d) => d.nodeId === res.nodes.find((n) => n.key === 'alpha')?.id)
  const betaDelivery = deliveries.find((d) => d.nodeId === res.nodes.find((n) => n.key === 'beta')?.id)
  assert.ok(alphaDelivery)
  assert.ok(betaDelivery)
  assert.equal(alphaDelivery.fullReads.length, 1)
  assert.equal(alphaDelivery.fullReads[0].path, '/children/alpha/a.txt')
  assert.equal(betaDelivery.fullReads.length, 0)
  assert.equal(betaDelivery.shellReads.length, 1)
  assert.equal(betaDelivery.shellReads[0].path, '/children/beta/b.txt')

  const partitions = partitionFeedback(res.nodes, store.sessionUsage(res.runId))
  assert.equal(partitions.length, 1)
  assert.equal(partitions[0].childPasses, 2)

  const digest = buildFailureDigest(store, res.runId)
  const intSession = digest.sessions.find((s) => s.role === 'worker-integrate')
  assert.ok(intSession)
  assert.equal(intSession.toolSummary.failedCommands, 1)
  assert.equal(intSession.toolSummary.byTool.read_file, 1)
  assert.equal(intSession.toolSummary.byTool.run_command, 2)
})

void test('frozen experiment validates cold-start RSI cycle evaluation, promotion, transfer, and audit without experiment_budget', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'rsi-cycle-audit-'))
  t.after(() => {
    rmSync(dir, { recursive: true, force: true })
  })

  const tasksDir = join(dir, 'tasks')
  const liveDir = join(dir, 'live')
  const baseSmoke = JSON.parse(readFileSync(join(process.cwd(), 'cases/smoke-sum/case.json'), 'utf8')) as ReturnType<
    typeof caseDefinition.parse
  >
  const taskSpecs: { family: string; file: string; nums: number[]; sum: number }[] = [
    { family: 'dev', file: 'dev', nums: [1, 2], sum: 3 },
    { family: 'h1', file: 'h1', nums: [3, 4], sum: 7 },
    { family: 'h2', file: 'h2', nums: [5, 6], sum: 11 },
    { family: 'xfer', file: 'xfer', nums: [7, 8], sum: 15 },
  ]
  for (const item of taskSpecs) {
    const tDir = join(tasksDir, item.file)
    const inDir = join(tDir, 'inputs')
    const vDir = join(tDir, 'verifier')
    const spec = structuredClone(baseSmoke)
    spec.name = item.file
    spec.config = { ...TEST_CONFIG }
    spec.method = methodBundle.parse(EMPTY_METHOD)
    spec.inputsDir = 'inputs'
    spec.verifier.dir = 'verifier'
    spec.verifier.command = ['/runtime/python3', '/verifier/verify.py']
    mkdirSync(inDir, { recursive: true })
    mkdirSync(vDir, { recursive: true })
    writeFileSync(join(inDir, 'numbers.json'), JSON.stringify(item.nums))
    writeFileSync(
      join(vDir, 'verify.py'),
      `import json, pathlib, sys\nif pathlib.Path('/candidate/answer.txt').read_text().strip() != str(sum(json.loads(pathlib.Path('/input/numbers.json').read_text()))): sys.exit(10)\n`,
    )
    writeFileSync(join(tDir, 'case.json'), JSON.stringify(spec))
  }
  const protocolPath = join(tasksDir, 'protocol.json')
  writeFileSync(
    protocolPath,
    JSON.stringify({
      role: 'worker',
      development: { family: 'dev', file: 'dev/case.json' },
      heldOut: [
        { family: 'h1', file: 'h1/case.json' },
        { family: 'h2', file: 'h2/case.json' },
      ],
      followUp: { family: 'xfer', file: 'xfer/case.json' },
    }),
  )

  const manifest = freezeExperiment(protocolPath)
  const frozen = fingerprint(manifest)
  const store = new Store(liveDir)
  try {
    publish(liveDir, 'manifest', manifest)
    const baseMethod = methodBundle.parse(EMPTY_METHOD)
    const baseRef = store.putJson(baseMethod)

    async function runFakeTrial(name: string, taskIdx: number, method: typeof baseMethod) {
      const task = manifest.tasks[taskIdx]
      const inputsRef = store.captureEntireDirectory(task.spec.inputsDir, task.spec.config.maxArtifactBytes)
      const verifierFiles = { 'verify.py': readFileSync(join(task.spec.verifier.dir, 'verify.py'), 'utf8') }
      const useAdopted = method.worker.includes('EXACT_SUM_HELPER')
      const res = await new SpecTreeEngine({
        store,
        config: task.spec.config,
        method,
        runner: makeMockRunner(async (req, call) => {
          if (req.role === 'planner-expand') {
            await call('commit_leaf', { rationale: 'leaf' })
            return
          }
          assert.equal(req.role, 'worker-leaf')
          const ans = useAdopted ? String(taskSpecs[taskIdx].sum) : '0'
          await call('write_file', { path: '/work/answer.txt', content: ans })
          await call('submit', { handoffNote: 'done' })
        }),
      }).run({
        name: task.spec.name,
        goal: task.spec.goal,
        outputs: task.spec.outputs,
        inputsRef,
        rootFeedback: 'private',
        rootVerifier: { command: task.spec.verifier.command, files: verifierFiles, timeoutMs: 15_000 },
      })
      publish(liveDir, name, { runId: res.runId, verdict: res.verdict })
      return res.runId
    }

    const devId = await runFakeTrial('development', 0, baseMethod)
    const proposal = await proposeMethod({
      store,
      config: manifest.tasks[0].spec.config,
      baseMethod,
      runIds: [devId],
      targetRole: 'worker',
      runner: makeMockRunner(async (_req, call) => {
        await call('write_file', {
          path: '/work/candidate/METHOD.md',
          content: 'EXACT_SUM_HELPER: compute exact sum of /input/numbers.json.',
        })
        await call('submit', { summary: 'Add exact integer sum rule.' })
      }),
    })
    const candRef = store.putJson(proposal.candidate)
    publish(liveDir, 'proposal', {
      runId: proposal.runId,
      candidate: proposal.candidate,
      baseMethodRef: baseRef,
      candidateRef: candRef,
    })

    const b0 = await runFakeTrial('baseline-0', 1, baseMethod)
    const c0 = await runFakeTrial('candidate-0', 1, proposal.candidate)
    const b1 = await runFakeTrial('baseline-1', 2, baseMethod)
    const c1 = await runFakeTrial('candidate-1', 2, proposal.candidate)
    const decision = decide(store, devId, [
      { baseline: b0, candidate: c0 },
      { baseline: b1, candidate: c1 },
    ])
    assert.equal(decision.promote, true)
    publish(liveDir, 'decision', decision)

    const xb = await runFakeTrial('next-baseline', 3, baseMethod)
    const xc = await runFakeTrial('next-active', 3, proposal.candidate)
    const transfer = decide(store, devId, [{ baseline: xb, candidate: xc }])
    assert.equal(transfer.promote, true)
    publish(liveDir, 'transfer', transfer)
    publish(liveDir, 'result', { status: 'confirmed', activeRef: candRef, frozen })

    // Verify zero experiment_budget table exists in sqlite
    const tables = store.db
      .prepare("SELECT name FROM sqlite_master WHERE type='table'")
      .all()
      .map((r) => String(r.name))
    assert.equal(tables.includes('experiment_budget'), false)
    assert.equal(tables.includes('development_runs'), false)
  } finally {
    store.close()
  }

  // Lock liveDir and spec-tree.sqlite read-only to prove auditCycle uses Store.openReadOnly with zero writes.
  const liveDb = join(liveDir, 'spec-tree.sqlite')
  chmodSync(liveDb, 0o444)
  chmodSync(liveDir, 0o555)
  let audited: ReturnType<typeof auditCycle>
  try {
    audited = auditCycle(liveDir)
    assert.equal(existsSync(liveDb + '-wal'), false)
    assert.equal(existsSync(liveDb + '-shm'), false)
  } finally {
    chmodSync(liveDir, 0o700)
    chmodSync(liveDb, 0o600)
  }
  assert.equal(audited.status, 'confirmed')
  assert.equal(audited.records.length, 7)
})

void test('report.mjs emits self-contained replay summaries without dangling CAS refs and keeps store read-only', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'paired-report-'))
  const tasksDir = join(dir, 'tasks')
  const pairedDir = join(dir, 'paired')
  mkdirSync(join(tasksDir, 'sum', 'inputs'), { recursive: true })
  mkdirSync(join(tasksDir, 'sum', 'verifier'), { recursive: true })
  mkdirSync(pairedDir, { recursive: true })

  const dbPath = join(pairedDir, 'spec-tree.sqlite')
  const objectsDir = join(pairedDir, 'objects')
  const shaDir = join(objectsDir, 'sha256')
  t.after(() => {
    if (existsSync(objectsDir)) chmodSync(objectsDir, 0o700)
    if (existsSync(shaDir)) chmodSync(shaDir, 0o700)
    if (existsSync(dbPath)) chmodSync(dbPath, 0o600)
    rmSync(dir, { recursive: true, force: true })
  })

  const baseSmoke = JSON.parse(readFileSync(join(process.cwd(), 'cases/smoke-sum/case.json'), 'utf8')) as ReturnType<
    typeof caseDefinition.parse
  >
  const spec = structuredClone(baseSmoke)
  spec.name = 'sum-check'
  spec.config = { ...TEST_CONFIG, maxDepth: 1, maxRevisions: 0 }
  spec.method = methodBundle.parse(EMPTY_METHOD)
  spec.inputsDir = 'inputs'
  spec.verifier.dir = 'verifier'
  spec.verifier.command = ['/runtime/python3', '/verifier/verify.py']
  writeFileSync(join(tasksDir, 'sum', 'inputs', 'numbers.json'), '[1, 2]')
  writeFileSync(
    join(tasksDir, 'sum', 'verifier', 'verify.py'),
    "import json, pathlib, sys\nif pathlib.Path('/candidate/answer.txt').read_text().strip() != str(sum(json.loads(pathlib.Path('/input/numbers.json').read_text()))): sys.exit(10)\n",
  )
  writeFileSync(join(tasksDir, 'sum', 'case.json'), JSON.stringify(spec))
  writeFileSync(
    join(tasksDir, 'method.json'),
    JSON.stringify({ planner: 'Plan clearly.', worker: 'Check the exact sum.', workerFiles: {} }),
  )
  const protocolPath = join(tasksDir, 'protocol.json')
  writeFileSync(
    protocolPath,
    JSON.stringify({
      rounds: 1,
      method: 'method.json',
      tasks: [{ family: 'sum', file: 'sum/case.json' }],
    }),
  )

  const store = new Store(pairedDir)
  try {
    const manifest = freeze(protocolPath, store, 'https://example.org/v1')
    const ref = store.putJson(manifest)
    publish(pairedDir, 'manifest', manifest)

    const arms = []
    for (const arm of manifest.plan) {
      const task = manifest.tasks[arm.index]
      const config = { ...task.spec.config, maxDepth: arm.mode === 'leaf-only' ? 0 : task.spec.config.maxDepth }
      const verifierFiles = readVerifierFiles(task.spec.verifier.dir, store, config.maxArtifactBytes)
      const res = await new SpecTreeEngine({
        store,
        config,
        method: task.spec.method,
        runner: makeMockRunner(async (req, call) => {
          if (req.role === 'planner-expand') {
            await call('commit_leaf', { rationale: 'leaf' })
            return
          }
          await call('write_file', { path: '/work/answer.txt', content: arm.mode === 'spec-tree' ? '3' : '0' })
          await call('submit', { handoffNote: arm.mode })
        }),
      }).run({
        name: `${task.spec.name}:${arm.mode}`,
        goal: task.spec.goal,
        outputs: task.spec.outputs,
        inputsRef: task.inputsRef,
        rootFeedback: 'private',
        rootVerifier: {
          command: task.spec.verifier.command,
          files: verifierFiles,
          timeoutMs: task.spec.verifier.timeoutMs,
        },
      })

      const reqStmt = store.db.prepare(
        `INSERT INTO requests(id, runId, sessionId, purpose, provider, model, status, inputTokens, outputTokens, totalTokens, reservedTokens, requestRef, gatewayId, started, ended, error)
         VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      )
      for (const [idx, session] of store.listSessions(res.runId).entries()) {
        const role = session.role.startsWith('planner-') ? 'planner' : 'worker'
        const expected = config.models[role]
        const reqRef = store.putJson({ model: expected.model, reasoning_effort: expected.effort })
        reqStmt.run(
          `${res.runId}-req-${String(idx)}`,
          res.runId,
          session.id,
          'work',
          expected.provider,
          expected.model,
          200,
          10,
          5,
          15,
          20,
          reqRef,
          null,
          session.started,
          session.ended ?? session.started + 1,
          null,
        )
      }

      arms.push({ ...arm, runId: res.runId, verdict: res.verdict, usage: store.runUsage(res.runId) })
    }
    publish(pairedDir, 'status', { ref, arms, complete: true })
  } finally {
    store.close()
  }

  const beforeBlobs = readdirSync(shaDir).sort()
  const beforeDb = readFileSync(dbPath)
  assert.equal(existsSync(dbPath + '-wal'), false)
  assert.equal(existsSync(dbPath + '-shm'), false)

  chmodSync(dbPath, 0o444)
  chmodSync(shaDir, 0o555)
  chmodSync(objectsDir, 0o555)
  try {
    await report(pairedDir)
    assert.equal(existsSync(dbPath + '-wal'), false)
    assert.equal(existsSync(dbPath + '-shm'), false)
    assert.deepEqual(readdirSync(shaDir).sort(), beforeBlobs)
    assert.equal(Buffer.compare(readFileSync(dbPath), beforeDb), 0)
  } finally {
    chmodSync(objectsDir, 0o700)
    chmodSync(shaDir, 0o700)
    chmodSync(dbPath, 0o600)
  }

  const reportDoc = JSON.parse(readFileSync(join(pairedDir, 'report.json'), 'utf8')) as {
    complete: boolean
    records: {
      mode: string
      verdict: string
      receipt: string
      delivery: string
      replay: { matched: boolean; passed: boolean; exitCode: number | null; reward?: number }
    }[]
  }
  assert.equal(reportDoc.complete, true)
  assert.equal(reportDoc.records.length, 2)
  const treeRec = reportDoc.records.find((r) => r.mode === 'spec-tree')
  const leafRec = reportDoc.records.find((r) => r.mode === 'leaf-only')
  assert.ok(treeRec && leafRec)
  assert.deepEqual(treeRec.replay, { matched: true, passed: true, exitCode: 0 })
  assert.deepEqual(leafRec.replay, { matched: true, passed: false, exitCode: 10 })
  for (const rec of reportDoc.records) {
    assert.equal(typeof rec.replay, 'object')
    assert.ok(existsSync(join(shaDir, rec.receipt.slice('sha256:'.length))))
    assert.ok(existsSync(join(shaDir, rec.delivery.slice('sha256:'.length))))
  }
})

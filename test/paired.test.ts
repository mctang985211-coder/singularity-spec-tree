import assert from 'node:assert/strict'
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import type { ToolRunContext } from '@deepseek-ai/dsh-tools'
import { auditCycle } from '../scripts/audit-cycle.mjs'
import { failureKind, fingerprint } from '../scripts/evidence.mjs'
import { decide, freezeExperiment } from '../scripts/lib/experiment.mjs'
import { freeze, publish, schedule } from '../scripts/paired.mjs'
import { summarize } from '../scripts/report.mjs'
import { contribution, partitionFeedback } from '../src/contribution.ts'
import { SpecTreeEngine } from '../src/engine.ts'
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

  const audited = auditCycle(liveDir)
  assert.equal(audited.status, 'confirmed')
  assert.equal(audited.records.length, 7)
})

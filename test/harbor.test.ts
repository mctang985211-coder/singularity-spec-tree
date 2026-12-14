import assert from 'node:assert/strict'
import { execFileSync, spawn } from 'node:child_process'
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs'
import { createServer } from 'node:http'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import test from 'node:test'
import type { ToolRunContext } from '@deepseek-ai/dsh-tools'
import { buildAtifTrajectory, validateAtifTrajectory } from '../scripts/export-atif.mjs'
import { importHarborTask, parseSimpleToml } from '../scripts/import-harbor.mjs'
import { SpecTreeEngine } from '../src/engine.ts'
import { matchesReplay, receiptStatus, rootEvidence } from '../src/evidence.ts'
import { readVerifierFiles } from '../src/inputs.ts'
import type { SessionRequest, SessionRunner } from '../src/llm.ts'
import { createExecBridgeBackend } from '../src/sandbox-exec.ts'
import { caseDefinition, verifierReceipt, type MethodBundle, type RunConfig } from '../src/schema.ts'
import { Store } from '../src/store.ts'
import { runVerifier, storeVerifierFiles } from '../src/verifier.ts'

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
  concurrency: 2,
  maxDepth: 2,
  maxFanout: 4,
  maxRevisions: 1,
  maxArtifactBytes: 8 * 1024 * 1024,
  commandMs: 15_000,
  verifyTimeoutMs: 15_000,
  network: false,
  readonly: [],
  env: {},
}

const EMPTY_METHOD: MethodBundle = { planner: '', worker: '', workerFiles: {} }

function makeTmpDir(prefix: string) {
  const dir = mkdtempSync(join(tmpdir(), prefix))
  return {
    dir,
    cleanup: () => { rmSync(dir, { recursive: true, force: true }) },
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
    let now = Date.now()
    const traceEvents: unknown[] = [
      {
        type: 'system/message',
        time: now++,
        data: { message: { role: 'system', content: [{ type: 'text', text: req.prompt }] } },
      },
      {
        type: 'user/message',
        time: now++,
        data: { content: [{ type: 'text', text: req.assignment }] },
      },
      {
        type: 'request/header',
        time: now++,
        data: { header: { config: { model: req.model.model, reasoningEffort: req.model.effort } } },
      },
    ]
    let step = 0
    const call = async (name: string, args: Record<string, unknown> | string) => {
      step++
      const def = toolMap.get(name)
      assert.ok(def, `Unknown tool "${name}"`)
      const callId = `call-${String(step)}`
      traceEvents.push({
        type: 'assistant/message',
        time: now++,
        data: {
          message: {
            role: 'assistant',
            content: [
              { type: 'reasoning', text: `Call ${name}` },
              {
                type: 'tool-call',
                id: callId,
                name,
                arguments: typeof args === 'string' ? args : JSON.stringify(args),
              },
            ],
            source: { model: req.model.model },
          },
          usage: { inputTokens: 100, outputTokens: 20, cacheReadTokens: 30, totalTokens: 150 },
        },
      })
      const execCtx = { signal: req.signal, concludeTurn: () => {} } as unknown as ToolRunContext
      const result = await def.execute(args, execCtx)
      traceEvents.push({
        type: 'tool/result',
        time: now++,
        data: {
          message: {
            role: 'tool',
            toolCallId: callId,
            isError: false,
            content: [{ type: 'text', text: JSON.stringify(result) }],
          },
        },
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

void test('1. Root oracle reward.json pass, reward=0 deliberate rejection, precedence, and schema bounds', async (t) => {
  const { dir, cleanup } = makeTmpDir('spec-tree-harbor-rjson-')
  const store = new Store(dir)
  t.after(() => {
    store.close()
    cleanup()
  })

  const inputsRef = store.putTextFiles('artifact', { 'target.txt': '42\n' })
  const passSpec = {
    command: ['/bin/sh', '/verifier/check.sh'],
    files: {
      'check.sh': [
        '#!/bin/sh',
        'set -eu',
        'val=$(cat /candidate/out.txt)',
        'if [ "$val" = "42" ]; then',
        '  echo \'{"reward": 1, "accuracy": 0.95, "passed_cases": 19, "tag": "exact"}\' > /logs/verifier/reward.json',
        '  exit 0',
        'fi',
        'echo \'{"reward": 0, "accuracy": 0.2}\' > /logs/verifier/reward.json',
        'exit 0',
        '',
      ].join('\n'),
    },
    timeoutMs: 10_000,
  }
  const passRef = storeVerifierFiles(store, passSpec)

  const goodRes = await runVerifier({
    store,
    spec: passSpec,
    verifierRef: passRef,
    origin: 'root-oracle',
    candidateRef: store.putTextFiles('artifact', { 'out.txt': '42' }),
    inputsRef,
    interfaceRef: null,
  })
  assert.equal(goodRes.receipt.passed, true)
  assert.equal(goodRes.receipt.exitCode, 0)
  assert.equal(goodRes.receipt.reward, 1)
  assert.deepEqual(goodRes.receipt.metrics, { reward: 1, accuracy: 0.95, passed_cases: 19, tag: 'exact' })

  const rejectRunner = makeMockRunner(async (req, call) => {
    if (req.role === 'planner-expand') {
      await call('commit_leaf', { rationale: 'leaf' })
      return
    }
    await call('write_file', { path: '/work/out.txt', content: '99' })
    await call('submit', { handoffNote: 'wrote 99' })
  })
  const rejectedRun = await new SpecTreeEngine({
    store,
    runner: rejectRunner,
    config: { ...TEST_CONFIG, maxDepth: 0, maxRevisions: 0 },
    method: EMPTY_METHOD,
  }).run({
    name: 'harbor-reward-zero',
    goal: 'Write 42 to out.txt',
    outputs: ['out.txt'],
    inputsRef,
    rootFeedback: 'private',
    rootVerifier: passSpec,
  })
  assert.equal(rejectedRun.verdict, 'fail')
  assert.ok(rejectedRun.rootReceipt)
  assert.equal(rejectedRun.rootReceipt.passed, false)
  assert.equal(rejectedRun.rootReceipt.exitCode, 0)
  assert.equal(rejectedRun.rootReceipt.reward, 0)
  assert.deepEqual(rejectedRun.rootReceipt.metrics, { reward: 0, accuracy: 0.2 })
  assert.equal(rejectedRun.rootReceipt.executionError, undefined)
  const ev = rootEvidence(store, rejectedRun.runId)
  assert.equal(ev.receipt.reward, 0)
  assert.equal(ev.receipt.passed, false)
  assert.equal(receiptStatus(ev.receipt), 'rejected')
  assert.equal(receiptStatus({ ...ev.receipt, passed: true }), 'execution-error')
  assert.equal(matchesReplay(ev.receipt, goodRes.receipt), false)
  assert.equal(matchesReplay(goodRes.receipt, { ...goodRes.receipt, reward: 0.5 }), false)

  // reward.json single numeric metric fallback & reward.json + reward.txt fallback
  const multiMetricSpec = {
    command: ['/bin/sh', '/verifier/check.sh'],
    files: {
      'check.sh': [
        '#!/bin/sh',
        'echo \'{"accuracy": 0.85, "label": "ok"}\' > /logs/verifier/reward.json',
        'echo "1" > /logs/verifier/reward.txt',
        '',
      ].join('\n'),
    },
    timeoutMs: 10_000,
  }
  const mmRes = await runVerifier({
    store,
    spec: multiMetricSpec,
    verifierRef: storeVerifierFiles(store, multiMetricSpec),
    origin: 'root-oracle',
    candidateRef: store.putTextFiles('artifact', { 'out.txt': '1' }),
    inputsRef,
    interfaceRef: null,
  })
  assert.equal(mmRes.receipt.passed, true)
  assert.equal(mmRes.receipt.reward, 1)
  assert.deepEqual(mmRes.receipt.metrics, { accuracy: 0.85, label: 'ok' })

  const ambiguous = {
    ...multiMetricSpec,
    files: { 'check.sh': `echo '{"accuracy":0,"checks":4}' > /logs/verifier/reward.json` },
  }
  const unscored = await runVerifier({
    store,
    spec: ambiguous,
    verifierRef: storeVerifierFiles(store, ambiguous),
    origin: 'root-oracle',
    candidateRef: goodRes.receipt.candidateRef,
    inputsRef,
    interfaceRef: null,
  })
  assert.equal(unscored.receipt.passed, false)
  assert.equal(receiptStatus(unscored.receipt), 'execution-error')
  assert.match(unscored.receipt.executionError ?? '', /numeric reward/)

  // reward.json malformed nested object -> executionError
  const badJsonSpec = {
    command: ['/bin/sh', '/verifier/check.sh'],
    files: {
      'check.sh': '#!/bin/sh\necho \'{"reward": 1, "nested": {"x": 1}}\' > /logs/verifier/reward.json\n',
    },
    timeoutMs: 10_000,
  }
  const badJsonRes = await runVerifier({
    store,
    spec: badJsonSpec,
    verifierRef: storeVerifierFiles(store, badJsonSpec),
    origin: 'root-oracle',
    candidateRef: store.putTextFiles('artifact', { 'out.txt': '1' }),
    inputsRef,
    interfaceRef: null,
  })
  assert.equal(badJsonRes.receipt.passed, false)
  assert.match(badJsonRes.receipt.executionError ?? '', /Invalid Harbor reward\.json metric/)

  // Schema rejects NaN/Infinity on reward & metrics
  assert.throws(() =>
    verifierReceipt.parse({ ...goodRes.receipt, reward: Number.NaN }),
  )
  assert.throws(() =>
    verifierReceipt.parse({ ...goodRes.receipt, metrics: { x: Number.POSITIVE_INFINITY } }),
  )

  // reward=1 with exit 10 -> deliberate reject; reward=1 with exit 1 -> executionError
  const exitCheckSpec = {
    command: ['/bin/sh', '/verifier/check.sh'],
    files: {
      'check.sh': [
        '#!/bin/sh',
        'echo \'{"reward": 1}\' > /logs/verifier/reward.json',
        'exit "$(cat /candidate/code.txt)"',
        '',
      ].join('\n'),
    },
    timeoutMs: 10_000,
  }
  const exitCheckRef = storeVerifierFiles(store, exitCheckSpec)
  const rej10 = await runVerifier({
    store,
    spec: exitCheckSpec,
    verifierRef: exitCheckRef,
    origin: 'root-oracle',
    candidateRef: store.putTextFiles('artifact', { 'code.txt': '10' }),
    inputsRef,
    interfaceRef: null,
  })
  assert.equal(rej10.receipt.passed, false)
  assert.equal(rej10.receipt.exitCode, 10)
  assert.equal(rej10.receipt.executionError, undefined)

  const err1 = await runVerifier({
    store,
    spec: exitCheckSpec,
    verifierRef: exitCheckRef,
    origin: 'root-oracle',
    candidateRef: store.putTextFiles('artifact', { 'code.txt': '1' }),
    inputsRef,
    interfaceRef: null,
  })
  assert.equal(err1.receipt.passed, false)
  assert.equal(err1.receipt.exitCode, 1)
  assert.match(err1.receipt.executionError ?? '', /unexpected verifier exit 1/)
})

void test('2. Root oracle reward.txt pass, exit-0 reject with rootEvidence, and malformed fail-closed', async (t) => {
  const { dir, cleanup } = makeTmpDir('spec-tree-harbor-rtxt-')
  const store = new Store(dir)
  t.after(() => {
    store.close()
    cleanup()
  })

  const inputsRef = store.putTextFiles('artifact', { 'n.txt': '1' })
  const txtSpec = {
    command: ['/bin/sh', '/verifier/check.sh'],
    files: {
      'check.sh': [
        '#!/bin/sh',
        'val=$(cat /candidate/out.txt)',
        'if [ "$val" = "pass" ]; then echo "1.0" > /logs/verifier/reward.txt; exit 0; fi',
        'if [ "$val" = "reject" ]; then echo "0" > /logs/verifier/reward.txt; exit 0; fi',
        'if [ "$val" = "nan" ]; then echo "NaN" > /logs/verifier/reward.txt; exit 0; fi',
        ': > /logs/verifier/reward.txt',
        '',
      ].join('\n'),
    },
    timeoutMs: 10_000,
  }
  const vRef = storeVerifierFiles(store, txtSpec)

  const passRes = await runVerifier({
    store,
    spec: txtSpec,
    verifierRef: vRef,
    origin: 'root-oracle',
    candidateRef: store.putTextFiles('artifact', { 'out.txt': 'pass' }),
    inputsRef,
    interfaceRef: null,
  })
  assert.equal(passRes.receipt.passed, true)
  assert.equal(passRes.receipt.reward, 1)
  assert.equal(passRes.receipt.executionError, undefined)

  // Deliberate reject via reward.txt=0 & exit 0 in engine passes rootEvidence
  const runner = makeMockRunner(async (req, call) => {
    if (req.role === 'planner-expand') {
      await call('commit_leaf', { rationale: 'leaf' })
      return
    }
    await call('write_file', { path: '/work/out.txt', content: 'reject' })
    await call('submit', { handoffNote: 'reject candidate' })
  })
  const rejectRun = await new SpecTreeEngine({
    store,
    runner,
    config: { ...TEST_CONFIG, maxDepth: 0, maxRevisions: 0 },
    method: EMPTY_METHOD,
  }).run({
    name: 'harbor-rtxt-reject',
    goal: 'Write pass',
    outputs: ['out.txt'],
    inputsRef,
    rootFeedback: 'private',
    rootVerifier: txtSpec,
  })
  assert.equal(rejectRun.verdict, 'fail')
  assert.ok(rejectRun.rootReceipt)
  assert.equal(rejectRun.rootReceipt.exitCode, 0)
  assert.equal(rejectRun.rootReceipt.reward, 0)
  assert.equal(rootEvidence(store, rejectRun.runId).receipt.passed, false)

  for (const badMode of ['nan', 'empty']) {
    const res = await runVerifier({
      store,
      spec: txtSpec,
      verifierRef: vRef,
      origin: 'root-oracle',
      candidateRef: store.putTextFiles('artifact', { 'out.txt': badMode }),
      inputsRef,
      interfaceRef: null,
    })
    assert.equal(res.receipt.passed, false)
    assert.match(res.receipt.executionError ?? '', /Invalid Harbor reward\.txt/)
  }
})

void test('3. Child verifier (planner-spec) NEVER mounts /logs/verifier and keeps strict binary exit-0/10 contract', async (t) => {
  const { dir, cleanup } = makeTmpDir('spec-tree-harbor-child-')
  const store = new Store(dir)
  t.after(() => {
    store.close()
    cleanup()
  })

  const inputsRef = store.putTextFiles('artifact', { 'n.txt': '1' })
  const childSpec = {
    command: ['/bin/sh', '/verifier/check.sh'],
    files: {
      'check.sh': [
        '#!/bin/sh',
        'if [ -e /logs/verifier ]; then',
        '  echo "0" > /logs/verifier/reward.txt',
        '  echo "unexpected /logs/verifier mount" >&2',
        '  exit 2',
        'fi',
        'val=$(cat /candidate/out.txt)',
        'if [ "$val" = "crash" ]; then exit 3; fi',
        'if [ "$val" = "ok" ]; then exit 0; fi',
        'exit 10',
        '',
      ].join('\n'),
    },
    timeoutMs: 10_000,
  }
  const vRef = storeVerifierFiles(store, childSpec)

  const ok = await runVerifier({
    store,
    spec: childSpec,
    verifierRef: vRef,
    origin: 'planner-spec',
    candidateRef: store.putTextFiles('artifact', { 'out.txt': 'ok' }),
    inputsRef,
    interfaceRef: null,
  })
  assert.equal(ok.receipt.passed, true)
  assert.equal(ok.receipt.reward, undefined)
  assert.equal(ok.receipt.metrics, undefined)

  const crash = await runVerifier({
    store,
    spec: childSpec,
    verifierRef: vRef,
    origin: 'planner-spec',
    candidateRef: store.putTextFiles('artifact', { 'out.txt': 'crash' }),
    inputsRef,
    interfaceRef: null,
  })
  assert.equal(crash.receipt.passed, false)
  assert.equal(crash.receipt.exitCode, 3)
  assert.match(crash.receipt.executionError ?? '', /unexpected verifier exit 3/)
})

void test('4. ExecBridgeBackend enforces path security, HTTP auth, drain/cancel, fail-closed, and full engine run', async (t) => {
  const { dir, cleanup } = makeTmpDir('spec-tree-harbor-bridge-')
  const store = new Store(dir)
  const workDir = join(dir, 'w')
  const inputDir = join(dir, 'in')
  const outsideDir = join(dir, 'outside')
  mkdirSync(workDir, { recursive: true })
  mkdirSync(inputDir, { recursive: true })
  mkdirSync(outsideDir, { recursive: true })
  writeFileSync(join(inputDir, 'ro.txt'), 'readonly-data\n', 'utf8')
  writeFileSync(join(outsideDir, 'secret.txt'), 'secret\n', 'utf8')
  symlinkSync(join(outsideDir, 'secret.txt'), join(workDir, 'escape-file'))
  symlinkSync(outsideDir, join(workDir, 'escape-dir'))
  symlinkSync(join(outsideDir, 'missing.txt'), join(workDir, 'dangling'))

  const expectedToken = 'test-secret-token'
  let serverMode: 'normal' | 'bad-cleanup' | 'error-500' = 'normal'
  const cancelledIds: string[] = []
  const activeProcs = new Map<string, ReturnType<typeof spawn>>()

  const server = createServer((req, res) => {
    const auth = req.headers.authorization
    if (auth !== `Bearer ${expectedToken}`) {
      res.writeHead(401, { 'content-type': 'application/json' }).end(JSON.stringify({ error: 'Unauthorized' }))
      return
    }
    const chunks: Buffer[] = []
    req.on('data', (c: Buffer) => chunks.push(c))
    req.on('end', () => {
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as Record<string, unknown>
      if (req.url === '/cancel') {
        const execId = String(body.execId)
        cancelledIds.push(execId)
        const child = activeProcs.get(execId)
        if (child && !child.killed) child.kill('SIGKILL')
        res.writeHead(200, { 'content-type': 'application/json' }).end(JSON.stringify({ cancelled: Boolean(child) }))
        return
      }
      if (req.url !== '/run') {
        res.writeHead(404).end()
        return
      }
      if (serverMode === 'error-500') {
        res.writeHead(500).end('boom')
        return
      }
      const execId = String(body.execId)
      const command = body.command as string[]
      const mounts = [
        { target: '/work', source: String(body.work) },
        ...((body.writable as { source: string; target: string }[] | undefined) ?? []),
        ...((body.readonly as { source: string; target: string }[] | undefined) ?? []),
      ].sort((a, b) => b.target.length - a.target.length)
      const rewrite = (s: string) => {
        // Match HarborExecBridge's runtime aliases when executing on the host.
        if (s === '/runtime/python3') return 'python3'
        if (s === '/runtime/node') return 'node'
        let out = s
        for (const m of mounts) {
          const esc = m.target.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
          out = out.replace(new RegExp(`(?<![A-Za-z0-9_./-])${esc}(?=$|[/\\s"'=:;,)}\\]])`, 'gu'), m.source)
        }
        return out
      }
      const mappedCmd = command.map(rewrite)
      const mappedEnv: Record<string, string> = { ...process.env } as Record<string, string>
      for (const [k, v] of Object.entries((body.env as Record<string, string> | undefined) ?? {})) {
        mappedEnv[k] = rewrite(v)
      }
      const started = performance.now()
      const child = spawn(mappedCmd[0], mappedCmd.slice(1), {
        cwd: String(body.work),
        env: mappedEnv,
        stdio: ['pipe', 'pipe', 'pipe'],
      })
      activeProcs.set(execId, child)
      const outB: Buffer[] = []
      const errB: Buffer[] = []
      child.stdout.on('data', (c: Buffer) => outB.push(c))
      child.stderr.on('data', (c: Buffer) => errB.push(c))
      child.on('close', (code, signal) => {
        activeProcs.delete(execId)
        const wasCancelled = cancelledIds.includes(execId)
        res.writeHead(200, { 'content-type': 'application/json' }).end(
          JSON.stringify({
            code,
            signal,
            stdout: Buffer.concat(outB).toString('utf8'),
            stderr: Buffer.concat(errB).toString('utf8'),
            timedOut: false,
            cancelled: wasCancelled,
            truncated: false,
            elapsedMs: performance.now() - started,
            cleanupConfirmed: serverMode === 'bad-cleanup' ? false : true,
          }),
        )
      })
      child.stdin.end(typeof body.stdin === 'string' ? body.stdin : undefined)
    })
  })
  await new Promise<void>((resolveReady) => { server.listen(0, '127.0.0.1', resolveReady) })
  const addr = server.address()
  assert.ok(addr && typeof addr === 'object')
  const url = `http://127.0.0.1:${String(addr.port)}`
  t.after(async () => {
    await new Promise<void>((resolveClose) => { server.close(() => { resolveClose() }) })
    store.close()
    cleanup()
  })

  const backend = createExecBridgeBackend({ url, token: expectedToken })
  const sb = backend.create({ work: workDir, readonly: [{ source: inputDir, target: '/input' }] })

  // Virtual file operations & security checks
  await sb.file({ operation: 'write_file', path: '/work/hello.txt', content: 'alpha\nbeta\n' })
  await sb.file({ operation: 'edit_file', path: '/work/hello.txt', oldText: 'beta', newText: 'gamma' })
  const rd = await sb.file({ operation: 'read_file', path: '/work/hello.txt' })
  assert.ok('text' in rd && rd.text === 'alpha\ngamma\n')
  const ro = await sb.file({ operation: 'read_file', path: '/input/ro.txt' })
  assert.ok('text' in ro && ro.text === 'readonly-data\n')
  const ls = await sb.file({ operation: 'list_dir', path: '/work' })
  assert.ok('entries' in ls && ls.entries.some((e) => e.name === 'hello.txt'))

  await assert.rejects(() => sb.file({ operation: 'read_file', path: 'work/hello.txt' }), /absolute POSIX/)
  await assert.rejects(() => sb.file({ operation: 'read_file', path: '/work/../outside/secret.txt' }), /escapes virtual mount/)
  await assert.rejects(() => sb.file({ operation: 'read_file', path: '/unmapped/foo' }), /Unmapped virtual path/)
  await assert.rejects(() => sb.file({ operation: 'write_file', path: '/input/hack.txt', content: 'x' }), /read-only mount/)
  await assert.rejects(() => sb.file({ operation: 'edit_file', path: '/input/ro.txt', oldText: 'readonly', newText: 'x' }), /read-only mount/)
  await assert.rejects(() => sb.file({ operation: 'read_file', path: '/work/escape-file' }), /Symlink target escapes/)
  await assert.rejects(() => sb.file({ operation: 'write_file', path: '/work/escape-dir/pwn.txt', content: 'x' }), /Symlink ancestor escapes/)
  await assert.rejects(() => sb.file({ operation: 'read_file', path: '/work/dangling' }), /ENOENT/)

  // assertIdle() & drain() + /cancel
  const slowRun = sb.run(['/bin/sh', '-c', 'sleep 5'])
  assert.throws(() => { sb.assertIdle() }, /Active sandbox command/)
  await sb.drain()
  const slowRes = await slowRun
  assert.equal(slowRes.cancelled, true)
  assert.ok(cancelledIds.length >= 1)

  // timeoutMs triggers /cancel and reports timedOut=true
  const beforeCancelCount = cancelledIds.length
  const timedRes = await sb.run(['/bin/sh', '-c', 'sleep 5'], { timeoutMs: 80 })
  assert.equal(timedRes.timedOut, true)
  assert.equal(timedRes.cancelled, false)
  assert.ok(cancelledIds.length > beforeCancelCount)

  // Fail-closed on bad bearer token, HTTP 500, and cleanupConfirmed !== true
  const badAuthSb = createExecBridgeBackend({ url, token: 'wrong' }).create({ work: workDir })
  await assert.rejects(() => badAuthSb.run(['/bin/true']), /HTTP 401/)
  serverMode = 'error-500'
  await assert.rejects(() => sb.run(['/bin/true']), /HTTP 500/)
  serverMode = 'bad-cleanup'
  await assert.rejects(() => sb.run(['/bin/true']), /cleanupConfirmed/)
  serverMode = 'normal'

  // End-to-end SpecTreeEngine composite run using ExecBridgeBackend (zero RunConfig changes)
  const runner = makeMockRunner(async (req, call) => {
    if (req.role === 'planner-expand') {
      if (req.assignment.includes('Current depth: 0')) {
        await call('commit_partition', {
          rationale: 'split into two modules',
          interfaces: { 'fmt.txt': 'PREFIX=bridge-' },
          children: [
            { key: 'part-a', goal: 'Write a.txt', outputs: ['a.txt'], dependsOn: [] },
            { key: 'part-b', goal: 'Write b.txt from a', outputs: ['b.txt'], dependsOn: ['part-a'] },
          ],
        })
      } else {
        await call('commit_leaf', { rationale: 'leaf child' })
      }
      return
    }
    if (req.role === 'planner-verifier') {
      const keyMatch = /"key": "([^"]+)"/.exec(req.assignment)
      assert.ok(keyMatch)
      const out = keyMatch[1] === 'part-a' ? 'a.txt' : 'b.txt'
      await call('commit_verifier', {
        command: ['/bin/sh', '/verifier/check.sh'],
        files: {
          'check.sh': [
            '#!/bin/sh',
            'CANDIDATE_ROOT="${CANDIDATE_DIR:-/candidate}"',
            `if [ ! -s "$CANDIDATE_ROOT/${out}" ]; then exit 10; fi`,
            `if grep -q INVALID "$CANDIDATE_ROOT/${out}"; then exit 10; fi`,
            'exit 0',
            '',
          ].join('\n'),
        },
        timeoutMs: 10_000,
      })
      return
    }
    if (req.role === 'worker-leaf') {
      const isA = req.assignment.includes('Leaf Execution: part-a')
      const out = isA ? 'a.txt' : 'b.txt'
      await call('write_file', { path: `/work/${out}`, content: isA ? 'bridge-A\n' : 'bridge-B\n' })
      await call('write_file', { path: '/work/bad.txt', content: 'INVALID\n' })
      await call('submit', {
        handoffNote: `wrote ${out}`,
        mutation: { path: out, replacement: 'bad.txt', violation: 'replaced with INVALID marker' },
      })
      return
    }
    await call('run_command', {
      argv: ['/bin/sh', '-c', 'cat /children/part-a/a.txt /children/part-b/b.txt > /work/final.txt'],
    })
    await call('submit', { handoffNote: 'integrated children' })
  })

  const bridgeConfig: RunConfig = {
    ...TEST_CONFIG,
    env: {
      CANDIDATE_DIR: '/candidate',
      LOGS_VERIFIER_DIR: '/logs/verifier',
    },
  }
  const engine = new SpecTreeEngine({ store, runner, config: bridgeConfig, method: EMPTY_METHOD, sandbox: backend })
  const res = await engine.run({
    name: 'bridge-composite',
    goal: 'Produce final.txt',
    outputs: ['final.txt'],
    inputsRef: store.putTextFiles('artifact', { 'seed.txt': 'ok' }),
    rootFeedback: 'private',
    rootVerifier: {
      command: ['/bin/sh', '/verifier/root.sh'],
      files: {
        'root.sh': [
          '#!/bin/sh',
          'CANDIDATE_ROOT="${CANDIDATE_DIR:-/candidate}"',
          'LOGS_ROOT="${LOGS_VERIFIER_DIR:-/logs/verifier}"',
          'if grep -q bridge-A "$CANDIDATE_ROOT/final.txt" && grep -q bridge-B "$CANDIDATE_ROOT/final.txt"; then',
          '  echo \'{"reward": 1, "bridge": true}\' > "$LOGS_ROOT/reward.json"',
          '  exit 0',
          'fi',
          'exit 10',
          '',
        ].join('\n'),
      },
      timeoutMs: 10_000,
    },
  })
  assert.equal(res.verdict, 'pass', res.error ?? undefined)
  assert.ok(res.rootReceipt)
  assert.equal(res.rootReceipt.reward, 1)
  assert.deepEqual(res.rootReceipt.metrics, { reward: 1, bridge: true })
  assert.equal(rootEvidence(store, res.runId).receipt.passed, true)
})

void test('5. import-harbor.mjs parses TOML, imports Harbor task, runs SpecTreeEngine, passes rootEvidence and exports redacted ATIF v1.7', async (t) => {
  const { dir, cleanup } = makeTmpDir('spec-tree-harbor-import-')
  t.after(cleanup)

  const parsedToml = parseSimpleToml([
    '# Harbor task config',
    '[verifier]',
    'timeout_sec = 25.5',
    '[agent]',
    'timeout_sec = 120',
    '[environment]',
    'allow_internet = true',
    '[metadata]',
    'tags = ["algo", "cli"] # inline comment',
    'outputs = ["answer.txt"]',
    '',
  ].join('\n'))
  assert.deepEqual(parsedToml, {
    verifier: { timeout_sec: 25.5 },
    agent: { timeout_sec: 120 },
    environment: { allow_internet: true },
    metadata: { tags: ['algo', 'cli'], outputs: ['answer.txt'] },
  })

  const harborTaskDir = join(dir, 'harbor-sum')
  mkdirSync(join(harborTaskDir, 'environment', 'data'), { recursive: true })
  mkdirSync(join(harborTaskDir, 'tests'), { recursive: true })
  writeFileSync(join(harborTaskDir, 'instruction.md'), 'Compute double of /input/data/val.txt into answer.txt.\n', 'utf8')
  writeFileSync(
    join(harborTaskDir, 'task.toml'),
    '[verifier]\ntimeout_sec = 15\n[agent]\ntimeout_sec = 60\n[environment]\nallow_internet = false\n[metadata]\noutputs = ["answer.txt"]\n',
    'utf8',
  )
  writeFileSync(join(harborTaskDir, 'environment', 'Dockerfile'), 'FROM ubuntu:24.04\nWORKDIR /app\n', 'utf8')
  writeFileSync(join(harborTaskDir, 'environment', 'docker-compose.yml'), 'services:\n  app: {}\n', 'utf8')
  writeFileSync(join(harborTaskDir, 'environment', 'data', 'val.txt'), '21\n', 'utf8')
  writeFileSync(
    join(harborTaskDir, 'tests', 'test.sh'),
    [
      '#!/bin/bash',
      'set -eu',
      '[[ "$PWD" == /app ]]',
      'got=$(tr -d "\\n\\r " < answer.txt 2>/dev/null || true)',
      'if [ "$got" = "42" ]; then',
      '  echo \'{"reward": 1, "score": 100, "exact": true}\' > "$LOGS_VERIFIER_DIR/reward.json"',
      '  exit 0',
      'fi',
      'echo "SECRET_ORACLE_EXPECTATION: expected 42 got $got" >&2',
      'echo \'{"reward": 0, "score": 0, "exact": false}\' > "$LOGS_VERIFIER_DIR/reward.json"',
      'exit 0',
      '',
    ].join('\n'),
    'utf8',
  )

  // Reject binary file inside tests/
  const badTask = join(dir, 'bad-binary-task')
  mkdirSync(join(badTask, 'tests'), { recursive: true })
  writeFileSync(join(badTask, 'instruction.md'), 'Do stuff', 'utf8')
  writeFileSync(join(badTask, 'tests', 'test.sh'), '#!/bin/sh\nexit 0\n', 'utf8')
  writeFileSync(join(badTask, 'tests', 'blob.bin'), Buffer.from([0, 1, 2, 255]))
  assert.throws(() => importHarborTask(badTask, join(dir, 'bad-out')), /UTF-8 text/)

  const importedDir = join(dir, 'imported-case')
  const { caseDef, harborSource } = importHarborTask(harborTaskDir, importedDir, {
    model: 'step-5',
    workdir: '/app',
  })
  const validatedCase = caseDefinition.parse(JSON.parse(readFileSync(join(importedDir, 'case.json'), 'utf8')))
  assert.deepEqual(validatedCase.outputs, ['answer.txt'])
  assert.equal(validatedCase.config.models.worker.model, 'step-5')
  assert.equal(validatedCase.config.models.planner.outputTokens, 16384)
  assert.equal(validatedCase.config.models.worker.outputTokens, 16384)
  assert.equal(existsSync(join(importedDir, 'inputs', 'Dockerfile')), false)
  assert.equal(existsSync(join(importedDir, 'inputs', 'docker-compose.yml')), false)
  assert.equal(readFileSync(join(importedDir, 'inputs', 'data', 'val.txt'), 'utf8'), '21\n')
  assert.equal(harborSource.workdir, '/app')
  assert.match(harborSource.dockerfile ?? '', /FROM ubuntu:24\.04/)

  const storeDir = join(dir, 'store')
  const store = new Store(storeDir)
  t.after(() => { store.close() })
  const inputsRef = store.captureEntireDirectory(
    resolve(importedDir, caseDef.inputsDir),
    caseDef.config.maxArtifactBytes,
    'artifact',
  )
  const verifierFiles = readVerifierFiles(
    resolve(importedDir, caseDef.verifier.dir),
    store,
    caseDef.config.maxArtifactBytes,
  )
  const runner = makeMockRunner(async (req, call) => {
    if (req.role === 'planner-expand') {
      await call('commit_leaf', { rationale: 'single file output' })
      return
    }
    const val = await call('read_file', { path: '/input/data/val.txt' })
    assert.ok(typeof val === 'object' && val !== null && 'text' in val)
    const doubled = String(Number(String(val.text).trim()) * 2)
    await call('write_file', { path: '/work/answer.txt', content: doubled + '\n' })
    await call('submit', { handoffNote: 'wrote answer.txt' })
  })

  const result = await new SpecTreeEngine({
    store,
    runner,
    config: { ...caseDef.config, maxDepth: 0 },
    method: caseDef.method,
  }).run({
    name: caseDef.name,
    goal: caseDef.goal,
    outputs: caseDef.outputs,
    inputsRef,
    rootFeedback: caseDef.feedback,
    rootVerifier: {
      command: caseDef.verifier.command,
      files: verifierFiles,
      timeoutMs: caseDef.verifier.timeoutMs,
    },
  })
  assert.equal(result.verdict, 'pass')
  assert.ok(result.rootReceipt)
  assert.equal(result.rootReceipt.reward, 1)
  assert.deepEqual(result.rootReceipt.metrics, { reward: 1, score: 100, exact: true })
  assert.equal(rootEvidence(store, result.runId).receipt.passed, true)

  // Verify default ["workspace"] staging fallback when task.toml omits metadata.outputs
  const wsTaskDir = join(dir, 'harbor-ws')
  mkdirSync(join(wsTaskDir, 'tests'), { recursive: true })
  writeFileSync(join(wsTaskDir, 'instruction.md'), 'Create out.txt in workdir.', 'utf8')
  writeFileSync(join(wsTaskDir, 'tests', 'test.sh'), '#!/bin/sh\ntest -f out.txt && echo 1 > "$LOGS_VERIFIER_DIR/reward.txt"\n', 'utf8')
  const wsCaseDir = join(dir, 'ws-case')
  const wsImported = importHarborTask(wsTaskDir, wsCaseDir)
  assert.deepEqual(wsImported.caseDef.outputs, ['workspace'])
  assert.match(wsImported.caseDef.goal, /Delivery requirement:.*workspace\//)
  assert.equal(existsSync(join(wsCaseDir, 'inputs')), true)

  const atif = validateAtifTrajectory(buildAtifTrajectory(store, result.runId, { redactPrivate: true }))
  const specTreeMeta = atif.extra?.spec_tree as Record<string, unknown>
  const rootReceiptMeta = specTreeMeta.rootReceipt as Record<string, unknown>
  assert.equal(rootReceiptMeta.passed, true)
  assert.equal(rootReceiptMeta.redacted, true)
  assert.equal(rootReceiptMeta.reward, 1)
  assert.deepEqual(rootReceiptMeta.metrics, { reward: 1, score: 100, exact: true })
  assert.equal(rootReceiptMeta.stdout, undefined)
  assert.equal(rootReceiptMeta.stderr, undefined)
  assert.equal(rootReceiptMeta.executionError, undefined)
  assert.equal(JSON.stringify(atif).includes('SECRET_ORACLE_EXPECTATION'), false)

  // cli.ts inspect surfaces root reward and metrics cleanly
  const inspectedRaw = execFileSync(process.execPath, ['src/cli.ts', 'inspect', storeDir, result.runId], {
    encoding: 'utf8',
  })
  const inspected = JSON.parse(inspectedRaw) as { reward?: number; metrics?: Record<string, unknown> }
  assert.equal(inspected.reward, 1)
  assert.deepEqual(inspected.metrics, { reward: 1, score: 100, exact: true })
})

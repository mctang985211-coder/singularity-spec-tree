import assert from 'node:assert/strict'
import { chmodSync, existsSync, mkdtempSync, readFileSync, rmSync, statSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import test from 'node:test'
import { ToolArgsError, type ToolRunContext } from '@deepseek-ai/dsh-tools'
import { summarizeSessionTools } from '../src/contribution.ts'
import { buildFailureDigest } from '../src/digest.ts'
import { messageIdentity, submittedDelivery } from '../src/export.ts'
import { readVerifierFiles } from '../src/inputs.ts'
import type { SessionRunner } from '../src/llm.ts'
import { sessionStarts, startSession } from '../src/provenance.ts'
import { Sandbox, type SandboxBackend } from '../src/sandbox.ts'
import { createExecBridgeBackend } from '../src/sandbox-exec.ts'
import { caseDefinition, createTaskNode, methodBundle, runConfig, topologicalWaves } from '../src/schema.ts'
import { Store } from '../src/store.ts'
import { classifyMessages, classifySubmitResult, parseTrace, type SftMessage } from '../src/trace.ts'
import { admitChildVerifier, dryRunVerifier, runVerifier, sanityCheckVerifier, storeVerifierFiles, verifierRejectionExitCode } from '../src/verifier.ts'
import { runWorker } from '../src/worker.ts'

function makeStore() {
  const dir = mkdtempSync(join(tmpdir(), 'spec-tree-vtest-'))
  return {
    store: new Store(dir),
    cleanup: () => {
      rmSync(dir, { recursive: true, force: true })
    },
  }
}

void test('sanityCheckVerifier rejects rubber-stamp, crash/non-10 exits, inline commands, and existence-only verifiers', async () => {
  const { store, cleanup } = makeStore()
  try {
    const inputsRef = store.putTextFiles('artifact', { 'data.txt': '42\n' })

    await assert.rejects(
      () =>
        sanityCheckVerifier({
          store,
          inputsRef,
          interfaceRef: null,
          outputs: ['answer.txt'],
          spec: {
            command: ['/runtime/python3', '-c', 'import sys; sys.exit(10)'],
            files: { 'check.py': 'import sys; print("/candidate"); sys.exit(10)\n' },
            timeoutMs: 10_000,
          },
        }),
      /must execute a declared script file under \/verifier\//,
    )

    await assert.rejects(
      () =>
        sanityCheckVerifier({
          store,
          inputsRef,
          interfaceRef: null,
          outputs: ['answer.txt'],
          spec: {
            command: ['/runtime/python3', '/verifier/check.py'],
            files: { 'check.py': 'print("/candidate always ok")\n' },
            timeoutMs: 10_000,
          },
        }),
      /Rubber-stamp verifier rejected/,
    )

    await assert.rejects(
      () =>
        sanityCheckVerifier({
          store,
          inputsRef,
          interfaceRef: null,
          outputs: ['answer.txt'],
          spec: {
            command: ['/runtime/python3', '/verifier/check.py'],
            files: { 'check.py': 'import sys\n_ = "/candidate/answer.txt"\nsys.exit(17)\n' },
            timeoutMs: 10_000,
          },
        }),
      /unexpected verifier exit 17 \(expected 0 or 10\)/,
    )

    await assert.rejects(
      () =>
        sanityCheckVerifier({
          store,
          inputsRef,
          interfaceRef: null,
          outputs: ['answer.txt'],
          spec: {
            command: ['/runtime/python3', '/verifier/check.py'],
            files: {
              'check.py': 'import pathlib, sys\nif not pathlib.Path("/candidate/answer.txt").is_file(): sys.exit(10)\n',
            },
            timeoutMs: 10_000,
          },
        }),
      /Rubber-stamp verifier rejected \(zero-byte-stubs\)/,
    )

    await assert.rejects(
      () =>
        sanityCheckVerifier({
          store,
          inputsRef,
          interfaceRef: null,
          outputs: ['answer.txt'],
          spec: {
            command: ['/runtime/python3', '/verifier/check.py'],
            files: {
              'check.py': 'import pathlib, sys\np = pathlib.Path("/candidate/answer.txt")\nif not p.is_file() or p.stat().st_size == 0: sys.exit(10)\n',
            },
            timeoutMs: 10_000,
          },
        }),
      /Rubber-stamp verifier rejected \(corrupt-payload-stubs\)/,
    )

    await assert.rejects(
      () =>
        sanityCheckVerifier({
          store,
          inputsRef,
          interfaceRef: null,
          outputs: ['answer.txt'],
          spec: {
            command: ['/runtime/python3', '/verifier/check.py'],
            files: { 'check.py': 'def broken(:\n  pass  # /candidate\n' },
            timeoutMs: 10_000,
          },
        }),
      /syntax check failed/i,
    )

    const ok = await sanityCheckVerifier({
      store,
      inputsRef,
      interfaceRef: null,
      outputs: ['answer.txt'],
      spec: {
        command: ['/runtime/python3', '/verifier/check.py'],
        files: {
          'check.py': [
            'import pathlib, sys',
            'p = pathlib.Path("/candidate/answer.txt")',
            'if not p.exists(): sys.exit(10)',
            'result = p.read_text().strip()',
            'if result != "42" and result != "042":',
            `    sys.exit(${String(verifierRejectionExitCode)})`,
          ].join('\n'),
        },
        timeoutMs: 10_000,
      },
    })
    assert.match(ok.verifierRef, /^sha256:/)

    const extlessFile = await sanityCheckVerifier({
      store,
      inputsRef,
      interfaceRef: null,
      outputs: ['Makefile'],
      spec: {
        command: ['/runtime/python3', '/verifier/check.py'],
        files: {
          'check.py': [
            'import pathlib, sys',
            'p = pathlib.Path("/candidate/Makefile")',
            'try:',
            '    txt = p.read_text()',
            'except FileNotFoundError:',
            '    sys.exit(10)',
            'if txt.strip() != "all:": sys.exit(10)',
          ].join('\n'),
        },
        timeoutMs: 10_000,
      },
    })
    assert.match(extlessFile.verifierRef, /^sha256:/)

    const extlessWithInputListdir = await sanityCheckVerifier({
      store,
      inputsRef,
      interfaceRef: null,
      outputs: ['Makefile'],
      spec: {
        command: ['/runtime/python3', '/verifier/check.py'],
        files: {
          'check.py': [
            'import os, pathlib, sys',
            '_ = os.listdir("/input")',
            'p = pathlib.Path("/candidate/Makefile")',
            'if not p.is_file() or p.read_text().strip() != "all:": sys.exit(10)',
          ].join('\n'),
        },
        timeoutMs: 10_000,
      },
    })
    assert.match(extlessWithInputListdir.verifierRef, /^sha256:/)

    const extlessDir = await sanityCheckVerifier({
      store,
      inputsRef,
      interfaceRef: null,
      outputs: ['outdir'],
      spec: {
        command: ['/runtime/python3', '/verifier/check.py'],
        files: {
          'check.py': [
            'import os, pathlib, sys',
            'd = pathlib.Path("/candidate/outdir")',
            'if not d.is_dir() or "ok.txt" not in os.listdir(d): sys.exit(10)',
          ].join('\n'),
        },
        timeoutMs: 10_000,
      },
    })
    assert.match(extlessDir.verifierRef, /^sha256:/)

    await assert.rejects(
      () =>
        sanityCheckVerifier({
          store,
          inputsRef,
          interfaceRef: null,
          outputs: ['a.txt'],
          spec: {
            command: ['/bin/bash', '/verifier/check.sh'],
            files: { 'check.sh': 'if [ -f /candidate/a.txt ]; then\n  echo ok\n' },
            timeoutMs: 10_000,
          },
        }),
      /Verifier syntax check failed for check\.sh/,
    )

    await assert.rejects(
      () =>
        sanityCheckVerifier({
          store,
          inputsRef,
          interfaceRef: null,
          outputs: ['a.txt'],
          spec: {
            command: ['/runtime/node', '/verifier/check.mjs'],
            files: { 'check.mjs': 'const x = "/candidate/a.txt"; function broken( {\n' },
            timeoutMs: 10_000,
          },
        }),
      /Verifier syntax check failed for check\.mjs/,
    )

    const dottedDir = await sanityCheckVerifier({
      store,
      inputsRef,
      interfaceRef: null,
      outputs: ['dir.v1/'],
      spec: {
        command: ['/runtime/python3', '/verifier/check.py'],
        files: {
          'check.py': [
            'import os, pathlib, sys',
            'd = pathlib.Path("/candidate/dir.v1")',
            'if not d.is_dir() or "ok.txt" not in os.listdir(d): sys.exit(10)',
          ].join('\n'),
        },
        timeoutMs: 10_000,
      },
    })
    assert.match(dottedDir.verifierRef, /^sha256:/)
  } finally {
    store.close()
    cleanup()
  }
})

void test('runVerifier preserves pass, rejection and crash receipts with unified exit-0/10 contract', async () => {
  const { store, cleanup } = makeStore()
  try {
    const inputsRef = store.putTextFiles('artifact', { 'n.txt': '10\n' })
    const spec = {
      command: ['/runtime/python3', '/verifier/check.py'],
      files: {
        'check.py': [
          'import pathlib, sys',
          'scratch = pathlib.Path("/work/build")',
          'scratch.mkdir()',
          '(scratch / "manifest").write_text("test")',
          'scratch.chmod(0o555)',
          'expected = int(pathlib.Path("/input/n.txt").read_text().strip()) * 2',
          'actual = int(pathlib.Path("/candidate/out.txt").read_text().strip())',
          'if actual != expected:',
          '    print(f"got {actual}, want {expected}", file=sys.stderr)',
          '    sys.exit(10)',
          'print("OK")',
        ].join('\n'),
      },
      timeoutMs: 10_000,
    }
    const verifierRef = storeVerifierFiles(store, spec)

    const goodRef = store.putTextFiles('artifact', { 'out.txt': '20\n' })
    const badRef = store.putTextFiles('artifact', { 'out.txt': '21\n' })

    const good = await runVerifier({
      store,
      spec,
      verifierRef,
      origin: 'root-oracle',
      candidateRef: goodRef,
      inputsRef,
      interfaceRef: null,
    })
    assert.equal(good.receipt.passed, true)
    assert.equal(good.receipt.exitCode, 0)

    const bad = await runVerifier({
      store,
      spec,
      verifierRef,
      origin: 'root-oracle',
      candidateRef: badRef,
      inputsRef,
      interfaceRef: null,
    })
    assert.equal(bad.receipt.passed, false)
    assert.equal(bad.receipt.exitCode, 10)
    assert.equal(bad.receipt.executionError, undefined)
    assert.match(bad.receipt.stderr, /got 21, want 20/)

    const crashSpec = {
      command: ['/runtime/python3', '/verifier/check.py'],
      files: {
        'check.py': [
          'import pathlib, sys',
          'scratch = pathlib.Path("/work/build")',
          'scratch.mkdir()',
          '(scratch / "manifest").write_text("test")',
          'scratch.chmod(0o555)',
          'v = pathlib.Path("/candidate/out.txt").read_text().strip()',
          'if v == "reject": sys.exit(10)',
          'raise RuntimeError("candidate-specific verifier crash")',
        ].join('\n'),
      },
      timeoutMs: 10_000,
    }
    const crashRef = storeVerifierFiles(store, crashSpec)
    const rejected = await runVerifier({
      store,
      spec: crashSpec,
      verifierRef: crashRef,
      origin: 'planner-spec',
      candidateRef: store.putTextFiles('artifact', { 'out.txt': 'reject' }),
      inputsRef,
      interfaceRef: null,
    })
    assert.equal(rejected.receipt.passed, false)
    assert.equal(rejected.receipt.exitCode, 10)
    assert.equal(rejected.receipt.executionError, undefined)

    const crashed = await runVerifier({
      store,
      spec: crashSpec,
      verifierRef: crashRef,
      origin: 'planner-spec',
      candidateRef: store.putTextFiles('artifact', { 'out.txt': 'boom' }),
      inputsRef,
      interfaceRef: null,
    })
    const rootCrash = await runVerifier({
      store,
      spec: crashSpec,
      verifierRef: crashRef,
      origin: 'root-oracle',
      candidateRef: badRef,
      inputsRef,
      interfaceRef: null,
    })
    assert.match(rootCrash.receipt.executionError ?? '', /unexpected verifier exit 1/)
    assert.equal(crashed.receipt.passed, false)
    assert.equal(crashed.receipt.exitCode, 1)
    assert.match(crashed.receipt.executionError ?? '', /unexpected verifier exit 1/)
  } finally {
    store.close()
    cleanup()
  }
})

void test('topologicalWaves orders diamond DAGs and rejects cycles', () => {
  const waves = topologicalWaves([
    { key: 'a', dependsOn: [] },
    { key: 'b', dependsOn: ['a'] },
    { key: 'c', dependsOn: ['a'] },
    { key: 'd', dependsOn: ['b', 'c'] },
  ])
  assert.deepEqual(waves, [['a'], ['b', 'c'], ['d']])

  assert.throws(
    () =>
      topologicalWaves([
        { key: 'x', dependsOn: ['y'] },
        { key: 'y', dependsOn: ['x'] },
      ]),
    /Cyclic dependsOn/,
  )
})

void test('capture rejects symlink ancestors, duplicate outputs and overlapping paths', (t) => {
  const { store, cleanup } = makeStore()
  t.after(() => { store.close(); cleanup() })
  writeFileSync(join(store.root, 'work', 'data'), 'value')
  symlinkSync('work', join(store.root, 'alias'))
  const capture = (...paths: string[]) => store.captureDirectory(store.root, paths, 100)
  assert.throws(() => capture('alias/data'), /Symlink output ancestor/)
  assert.throws(() => capture('work', 'work'), /Duplicate output/)
  assert.throws(() => capture('work/data', 'work'), /Overlapping outputs/)
  assert.throws(() => topologicalWaves([{ key: 'a', dependsOn: [] }, { key: 'a', dependsOn: [] }]), /Duplicate child/)
  assert.throws(() => topologicalWaves([{ key: 'a', dependsOn: [] }, { key: 'b', dependsOn: ['a', 'a'] }]), /Duplicate dependency/)
})

void test('Sandbox preserves /runtime on custom PATH and binds /nix/store only when configured readonly mounts need it', () => {
  const plain = new Sandbox({ work: '/tmp/w', env: { PATH: '/opt/bin:/usr/bin' } }).argv(['/bin/true'])
  const plainPathIdx = plain.indexOf('PATH')
  assert.equal(plain[plainPathIdx + 1], '/runtime:/opt/bin:/usr/bin')
  assert.equal(plain.includes('/nix/store'), false)

  const nixMount = new Sandbox({
    work: '/tmp/w',
    readonly: [{ source: '/nix/store/demo/bin', target: '/opt/bin' }],
    env: { PATH: '/opt/bin:/runtime:/usr/bin' },
  }).argv(['/bin/true'])
  const nixPathIdx = nixMount.indexOf('PATH')
  assert.equal(nixMount[nixPathIdx + 1], '/opt/bin:/runtime:/usr/bin')
  assert.ok(nixMount.includes('/nix/store'))
})

void test('built-in cases parse cleanly and reject missing/bad candidates with exit 10', async () => {
  const { store, cleanup } = makeStore()
  try {
    for (const name of ['smoke-sum', 'mini-sql-engine', 'multi-component-suite']) {
      const caseDir = resolve('cases', name)
      const spec = caseDefinition.parse(JSON.parse(readFileSync(join(caseDir, 'case.json'), 'utf8')))
      const inputsRef = store.captureEntireDirectory(join(caseDir, spec.inputsDir), spec.config.maxArtifactBytes)
      const files = readVerifierFiles(join(caseDir, spec.verifier.dir), store, spec.config.maxArtifactBytes)
      const vSpec = { command: spec.verifier.command, files, timeoutMs: spec.verifier.timeoutMs }
      const verifierRef = storeVerifierFiles(store, vSpec)
      const empty = await runVerifier({
        store,
        spec: vSpec,
        verifierRef,
        origin: 'root-oracle',
        candidateRef: store.putTextFiles('artifact', {}),
        inputsRef,
        interfaceRef: null,
      })
      assert.equal(empty.receipt.passed, false, `${name} empty candidate`)
      assert.equal(empty.receipt.exitCode, 10, `${name} empty exitCode`)
      assert.equal(empty.receipt.executionError, undefined, `${name} empty executionError`)
    }
  } finally {
    store.close()
    cleanup()
  }
})

void test('Store.openReadOnly performs zero writes, blocks mutations, and reads legacy 5-col session_start', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'spec-tree-ro-'))
  t.after(() => { rmSync(dir, { recursive: true, force: true }) })
  const missingDir = join(dir, 'does-not-exist')
  assert.throws(() => Store.openReadOnly(missingDir), /Store database not found/)
  assert.equal(existsSync(missingDir), false, 'openReadOnly must not create directories')

  const storeDir = join(dir, 'store')
  const rw = new Store(storeDir)
  const blobRef = rw.putBlob('hello world')
  const verifierSpecObj = { command: ['/bin/true'], files: { 'v.sh': 'echo /candidate\n' }, timeoutMs: 5000 }
  const verifierRef = storeVerifierFiles(rw, verifierSpecObj)
  const runId = 'ro-run-1'
  rw.createRun({ id: runId, name: 'ro-test', configRef: blobRef, methodRef: blobRef })
  const node = createTaskNode({
    id: 'ro-node-1', runId, parentId: null, depth: 0, key: 'root', goal: 'test', outputs: ['a.txt'],
    inputsRef: blobRef, interfaceRef: null, verifier: verifierSpecObj, verifierRef,
    verifierOrigin: 'root-oracle', feedback: 'private',
  })
  rw.saveNode(node)
  rw.setRunRoot(runId, node.id)
  startSession(rw, {
    id: 'ro-sess-1', runId, nodeId: node.id, role: 'worker-leaf', provider: 'mock', model: 'mock',
    prompt: 'p', assignment: 'a', tools: [], traceRef: null, outcome: 'completed', error: null, started: 1, ended: 2,
  }, undefined, undefined, 'parent-sess-0')
  rw.finishRun(runId, 'pass')
  rw.close()

  const dbPath = join(storeDir, 'spec-tree.sqlite')
  const before = statSync(dbPath)
  const ro = Store.openReadOnly(storeDir)
  try {
    assert.equal(ro.readOnly, true)
    assert.equal(ro.getRun(runId).verdict, 'pass')
    assert.equal(ro.getNode(node.id).key, 'root')
    assert.equal(ro.listNodes(runId).length, 1)
    assert.equal(ro.listSessions(runId).length, 1)
    assert.equal(ro.readBlob(blobRef).toString('utf8'), 'hello world')
    assert.equal(sessionStarts(ro, runId).get('ro-sess-1')?.parentSessionId, 'parent-sess-0')
    assert.throws(() => ro.transact(() => 1), /Store is open read-only/)
    assert.throws(() => ro.putBlob('x'), /Store is open read-only/)
    assert.throws(() => ro.putJson({ a: 1 }), /Store is open read-only/)
    assert.throws(() => { ro.createRun({ id: 'r2', name: 'x', configRef: blobRef, methodRef: blobRef }) }, /Store is open read-only/)
    assert.throws(() => { ro.setRunRoot(runId, node.id) }, /Store is open read-only/)
    assert.throws(() => { ro.finishRun(runId, 'fail') }, /Store is open read-only/)
    assert.throws(() => { ro.saveNode(node) }, /Store is open read-only/)
    assert.throws(() => {
      ro.saveSession({
        id: 's2', runId, nodeId: node.id, role: 'worker-leaf', provider: 'm', model: 'm',
        prompt: '', assignment: '', tools: [], traceRef: null, outcome: 'completed', error: null, started: 1, ended: 2,
      })
    }, /Store is open read-only/)
  } finally {
    ro.close()
  }
  const after = statSync(dbPath)
  assert.equal(after.size, before.size)
  assert.equal(after.mtimeMs, before.mtimeMs)
  assert.equal(existsSync(dbPath + '-wal'), false)
  assert.equal(existsSync(dbPath + '-shm'), false)

  // Verify openReadOnly succeeds even on a truly read-only directory (0555) and DB file (0444).
  chmodSync(dbPath, 0o444)
  chmodSync(storeDir, 0o555)
  try {
    const roLocked = Store.openReadOnly(storeDir)
    try {
      assert.equal(roLocked.getRun(runId).verdict, 'pass')
    } finally {
      roLocked.close()
    }
  } finally {
    chmodSync(storeDir, 0o755)
    chmodSync(dbPath, 0o644)
  }

  // Legacy 5-column session_start table without parentSessionId reads cleanly under openReadOnly.
  const legacyDir = join(dir, 'legacy')
  const legacyRw = new Store(legacyDir)
  legacyRw.createRun({ id: runId, name: 'legacy', configRef: blobRef, methodRef: blobRef })
  legacyRw.saveNode(node)
  legacyRw.saveSession({
    id: 'legacy-s1', runId, nodeId: node.id, role: 'worker-leaf', provider: 'm', model: 'm',
    prompt: '', assignment: '', tools: [], traceRef: null, outcome: 'completed', error: null, started: 1, ended: 2,
  })
  legacyRw.db.exec(`
    DROP TABLE session_start;
    CREATE TABLE session_start (
      sessionId TEXT PRIMARY KEY REFERENCES sessions(id),
      revision INTEGER NOT NULL,
      state TEXT NOT NULL,
      kind TEXT,
      verifierRef TEXT NOT NULL
    );
  `)
  legacyRw.db.prepare('INSERT INTO session_start VALUES (?, 0, ?, ?, ?)').run('legacy-s1', 'expanded', 'leaf', verifierRef)
  legacyRw.close()

  const legacyRo = Store.openReadOnly(legacyDir)
  try {
    const start = sessionStarts(legacyRo, runId).get('legacy-s1')
    assert.ok(start)
    assert.equal(start.revision, 0)
    assert.equal(start.parentSessionId, undefined)
  } finally {
    legacyRo.close()
  }
})

void test('classifySubmitResult and parseTrace handle structured and legacy submit/mutation outcomes', () => {
  const mutArgs = { mutation: { path: 'a.txt', replacement: 'bad', violation: 'wrong value' } }
  assert.equal(classifySubmitResult(mutArgs, false, null, false).status, 'missing-result')
  assert.equal(classifySubmitResult(mutArgs, false, null, false).mutation?.status, 'missing-result')

  // Legacy repair-available AND repair-limit-reached wording both map identically to mutation-accepted.
  const ev = JSON.stringify({ candidateRef: 'sha256:' + 'a'.repeat(64), receiptRef: 'sha256:' + 'b'.repeat(64), path: 'a.txt' })
  for (const text of [
    `Error: invalid arguments: Verifier accepted the mutation. Report a genuine gap via report_spec_conflict. ${ev}`,
    `Error: invalid arguments: Verifier accepted the mutation. Repair limit reached. Check the mutation against a concrete required behavior. ${ev}`,
  ]) {
    const out = classifySubmitResult(mutArgs, false, text, true)
    assert.equal(out.status, 'mutation-accepted')
    assert.equal(out.mutation?.status, 'accepted')
    assert.equal(out.mutation.accepted, true)
    assert.equal(out.mutation.path, 'a.txt')
  }

  const mutErr = classifySubmitResult(mutArgs, false, `Error: invalid arguments: Mutation verifier execution error: timeout ${ev}`, true)
  assert.equal(mutErr.status, 'mutation-error')
  assert.equal(mutErr.mutation?.status, 'error')

  const verRej = classifySubmitResult(mutArgs, false, 'Error: invalid arguments: Spec Verifier failed (exit=10, timedOut=false).', true)
  assert.equal(verRej.status, 'verifier-rejected')
  assert.equal(verRej.mutation?.status, 'not-run')
  assert.equal(verRej.mutation.reason, 'verifier-rejected')

  const verErr = classifySubmitResult(mutArgs, false, 'Error: invalid arguments: Spec Verifier failed (exit=1, timedOut=false).', true)
  assert.equal(verErr.status, 'verifier-error')
  assert.equal(verErr.mutation?.status, 'not-run')
  assert.equal(verErr.mutation.reason, 'verifier-error')

  const argErr = classifySubmitResult(mutArgs, false, 'Error: invalid arguments: Declared output is missing: a.txt', true)
  assert.equal(argErr.status, 'arg-error')
  assert.equal(argErr.mutation?.status, 'not-run')

  // Single-pass parseTrace captures compaction, header, retries, and tool outcomes.
  const trace = parseTrace([
    { type: 'request/header', time: 1, data: { header: { config: { model: 'test-m', reasoningEffort: 'high' } } } },
    { type: 'user/message', time: 2, data: { content: [{ type: 'text', text: 'do task' }] } },
    { type: 'compaction/start', time: 3, data: {} },
    { type: 'llm/retry', time: 4, data: { attempt: 1 } },
    {
      type: 'assistant/message',
      time: 5,
      data: {
        message: { content: [{ type: 'tool-call', id: 'c1', name: 'submit', arguments: JSON.stringify(mutArgs) }] },
        usage: { inputTokens: 10, outputTokens: 5, totalTokens: 15 },
      },
    },
    {
      type: 'tool/result',
      time: 6,
      data: {
        message: {
          toolCallId: 'c1',
          content: [{ type: 'text', text: JSON.stringify({ submitted: false, status: 'mutation-accepted', passed: false, mutation: { status: 'accepted', accepted: true, path: 'a.txt' } }) }],
        },
      },
    },
  ].map((e) => JSON.stringify(e)).join('\n'))
  assert.equal(trace.header.model, 'test-m')
  assert.equal(trace.header.reasoningEffort, 'high')
  assert.equal(trace.hasCompaction, true)
  assert.equal(trace.validity, 'valid')
  assert.equal(trace.toolResults.get('c1')?.submitOutcome?.status, 'mutation-accepted')
})

void test('putTextFiles and dryRunVerifier reject duplicate, overlapping, and oversized files as ToolArgsError', async (t) => {
  const { store, cleanup } = makeStore()
  t.after(() => { store.close(); cleanup() })
  const inputsRef = store.putTextFiles('artifact', {})
  assert.throws(() => store.putTextFiles('artifact', { 'a.py': '1', 'a.py/': '2' }), /Duplicate file path/)
  assert.throws(() => store.putTextFiles('artifact', { a: '1', 'a/b': '2' }), /Overlapping file paths/)
  assert.throws(() => store.putTextFiles('artifact', { 'big.txt': 'x'.repeat(20) }, 0o644, 10), /maxArtifactBytes/)

  const model = {
    provider: 'mock', model: 'mock', effort: 'low' as const,
    contextTokens: 16_000, outputTokens: 1024, toolCalls: 8, wallMs: 5000,
  }
  const deps = {
    store,
    runner: () => Promise.resolve({ trace: null }),
    config: runConfig.parse({
      models: { planner: model, worker: model },
      budget: { requests: 10, tokens: 10_000, wallMs: 10_000 },
      maxArtifactBytes: 64,
    }),
    method: methodBundle.parse({}),
  }
  const spec = {
    command: ['/bin/sh', '/verifier/v.sh'],
    files: { 'v.sh': 'test -f /candidate/a\n' },
    timeoutMs: 5000,
  }
  const badCandidates: Record<string, string>[] = [
    { a: '1', 'a/b': '2' },
    { 'a.py': '1', 'a.py/': '2' },
    { 'big.txt': 'x'.repeat(100) },
  ]
  for (const candidateFiles of badCandidates) {
    await assert.rejects(
      dryRunVerifier(deps, {
        spec, candidateFiles, inputsRef, interfaceRef: null,
        dependsOn: [], inheritedPlaceholders: [], signal: new AbortController().signal,
      }),
      (err: unknown) => err instanceof ToolArgsError,
    )
  }
  await assert.rejects(
    dryRunVerifier(deps, {
      spec: { ...spec, files: { 'v.sh': 'echo /candidate #' + 'x'.repeat(100) } },
      candidateFiles: {}, inputsRef, interfaceRef: null,
      dependsOn: [], inheritedPlaceholders: [], signal: new AbortController().signal,
    }),
    (err: unknown) => err instanceof ToolArgsError,
  )
})

void test('aborted admitChildVerifier, dryRunVerifier, and worker verifyDelivery throw abort instead of ToolArgsError or bogus receipt', async (t) => {
  const { store, cleanup } = makeStore()
  t.after(() => { store.close(); cleanup() })
  const inputsRef = store.putTextFiles('artifact', {})
  const model = {
    provider: 'mock', model: 'mock', effort: 'low' as const,
    contextTokens: 16_000, outputTokens: 1024, toolCalls: 8, wallMs: 5000,
  }
  const config = runConfig.parse({
    models: { planner: model, worker: model },
    budget: { requests: 10, tokens: 10_000, wallMs: 10_000 },
  })
  const method = methodBundle.parse({})
  const makeAbortingSandbox = (ctrl: AbortController): SandboxBackend => ({
    create: (policy) => ({
      policy,
      assertIdle() {},
      async drain() {},
      file() { throw new Error('unused') },
      run() {
        ctrl.abort(new Error('test-abort'))
        return Promise.resolve({
          code: null, signal: 'SIGKILL' as const, stdout: '', stderr: '',
          timedOut: false, cancelled: true, truncated: false, elapsedMs: 1, cleanupConfirmed: true as const,
        })
      },
    }),
  })
  const spec = {
    command: ['/runtime/python3', '/verifier/check.py'],
    files: { 'check.py': 'import sys; _="/candidate/a.txt"; sys.exit(10)\n' },
    timeoutMs: 5000,
  }

  // 1. admitChildVerifier abort during syntax check must NOT wrap as ToolArgsError
  const ctrl1 = new AbortController()
  await assert.rejects(
    admitChildVerifier(
      { store, runner: () => Promise.resolve({ trace: null }), config, method, sandbox: makeAbortingSandbox(ctrl1) },
      { spec, outputs: ['a.txt'], inputsRef, interfaceRef: null, dependsOn: [], inheritedPlaceholders: [], signal: ctrl1.signal, label: 'bad' },
    ),
    (err: unknown) => !(err instanceof ToolArgsError) && /test-abort/.test(String(err)),
  )

  // 2. dryRunVerifier abort during runVerifier must throw abort error
  const ctrl2 = new AbortController()
  await assert.rejects(
    dryRunVerifier(
      { store, runner: () => Promise.resolve({ trace: null }), config, method, sandbox: makeAbortingSandbox(ctrl2) },
      { spec, candidateFiles: { 'a.txt': '1' }, inputsRef, interfaceRef: null, dependsOn: [], inheritedPlaceholders: [], signal: ctrl2.signal },
    ),
    (err: unknown) => !(err instanceof ToolArgsError) && /test-abort/.test(String(err)),
  )

  // 3. worker private submit & public run_verifier/submit throw abort without recording bogus receipt
  const verifierRef = storeVerifierFiles(store, spec)
  for (const feedback of ['private', 'public'] as const) {
    const ctrl = new AbortController()
    const runId = `abort-run-${feedback}`
    const blobRef = store.putJson(config)
    store.createRun({ id: runId, name: runId, configRef: blobRef, methodRef: blobRef })
    const node = createTaskNode({
      id: `abort-node-${feedback}`, runId, parentId: null, depth: 0, key: 'root', goal: 'test',
      outputs: ['a.txt'], inputsRef, interfaceRef: null, verifier: spec, verifierRef,
      verifierOrigin: 'root-oracle', feedback, ...(feedback === 'private' ? { privateRejections: 0 } : {}),
    })
    store.saveNode(node)
    const workerSandbox: SandboxBackend = {
      create: (policy) => {
        const real = new Sandbox(policy)
        return {
          policy,
          assertIdle() { real.assertIdle() },
          drain() { return real.drain() },
          file(req, sig) { return real.file(req, sig) },
          run() {
            ctrl.abort(new Error('test-abort'))
            return Promise.resolve({
              code: null, signal: 'SIGKILL' as const, stdout: '', stderr: '',
              timedOut: false, cancelled: true, truncated: false, elapsedMs: 1, cleanupConfirmed: true as const,
            })
          },
        }
      },
    }
    const runner: SessionRunner = async (req) => {
      const execCtx = { signal: req.signal, concludeTurn() {} } as unknown as ToolRunContext
      const write = req.tools.find((tool) => tool.name === 'write_file')
      const targetTool = req.tools.find((tool) => tool.name === (feedback === 'private' ? 'submit' : 'run_verifier'))
      assert.ok(write && targetTool)
      await write.execute({ path: '/work/a.txt', content: '1' }, execCtx)
      await targetTool.execute(feedback === 'private' ? { handoffNote: 'x' } : {}, execCtx)
      return { trace: null }
    }
    await assert.rejects(
      runWorker(
        { store, runner, config, method, sandbox: workerSandbox },
        { node, mode: 'leaf', upstreamRefs: {}, inheritedRefs: {}, ctx: { runStarted: Date.now(), signal: ctrl.signal } },
      ),
      /test-abort/,
    )
    const saved = store.getNode(node.id)
    assert.equal(saved.receiptRef, null, 'aborted verifyDelivery must not persist bogus cancelled receipt')
    if (feedback === 'private') assert.equal(saved.privateRejections, 0)
  }
})

void test('ExecBridgeSandbox handles synchronous fetch throw without TDZ and skips graceTimer after finish', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'spec-tree-exec-fix-'))
  t.after(() => { rmSync(dir, { recursive: true, force: true }) })

  // 1. Synchronous fetch throw must not cause ReferenceError TDZ and must clean active handle
  const syncThrowSb = createExecBridgeBackend({
    url: 'http://127.0.0.1:1',
    fetch: () => { throw new Error('sync-fetch-boom') },
  }).create({ work: dir })
  await assert.rejects(() => syncThrowSb.run(['/bin/true']), (err: unknown) => !(err instanceof ReferenceError) && /sync-fetch-boom/.test(String(err)))
  syncThrowSb.assertIdle()

  // 2. Late /cancel resolution after /run rejects must NOT arm a dangling 5s graceTimer
  t.mock.timers.enable({ apis: ['setTimeout'] })
  let runSignal: AbortSignal | undefined
  const runDeferred = Promise.withResolvers<Response>()
  const cancelDeferred = Promise.withResolvers<Response>()
  const lateCancelSb = createExecBridgeBackend({
    url: 'http://127.0.0.1:1',
    fetch: (input, init) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url
      if (url.endsWith('/run')) {
        runSignal = init?.signal ?? undefined
        return runDeferred.promise
      }
      return cancelDeferred.promise
    },
  }).create({ work: dir })

  const ctrl = new AbortController()
  const running = lateCancelSb.run(['/bin/sleep', '10'], { signal: ctrl.signal })
  ctrl.abort(new Error('caller-abort'))
  runDeferred.reject(new Error('run-failed-early'))
  await assert.rejects(() => running, /run-failed-early/)
  lateCancelSb.assertIdle()

  // Now /cancel resolves AFTER /run has already settled; advancing timers >5s must NOT fire graceTimer.
  cancelDeferred.resolve(new Response(JSON.stringify({ ok: true }), { status: 200 }))
  await Promise.resolve()
  await Promise.resolve()
  t.mock.timers.tick(6_000)
  assert.equal(runSignal?.aborted, false, 'graceTimer must not arm after /run has already finished')
})

void test('Store.openReadOnly sees live writes even when -wal is 0 bytes', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'spec-tree-wal0-'))
  t.after(() => { rmSync(dir, { recursive: true, force: true }) })
  const rw = new Store(dir)
  t.after(() => { rw.close() })
  const ref = rw.putBlob('init')
  rw.createRun({ id: 'r1', name: 'first', configRef: ref, methodRef: ref })
  rw.db.exec('PRAGMA wal_checkpoint(TRUNCATE)')
  const walPath = join(dir, 'spec-tree.sqlite-wal')
  assert.equal(existsSync(walPath), true)
  assert.equal(statSync(walPath).size, 0)

  const ro = Store.openReadOnly(dir)
  t.after(() => { ro.close() })
  assert.equal(ro.getRun('r1').name, 'first')
  rw.createRun({ id: 'r2', name: 'live-after-zero-wal', configRef: ref, methodRef: ref })
  assert.equal(ro.getRun('r2').name, 'live-after-zero-wal')
})

void test('parseTrace object args, strict submit fallback, classifyMessages, digest cancellation, and export guards', (t) => {
  const { store, cleanup } = makeStore()
  t.after(() => { store.close(); cleanup() })

  // 1. parseTrace accepts object-typed tool-call arguments cleanly
  const objTrace = parseTrace([
    { type: 'user/message', data: { content: [{ type: 'text', text: 'hi' }] } },
    {
      type: 'assistant/message',
      data: {
        message: { content: [{ type: 'tool-call', id: 'c1', name: 'read_file', arguments: { path: '/input/a.txt' } }] },
      },
    },
    {
      type: 'tool/result',
      data: { message: { toolCallId: 'c1', content: [{ type: 'text', text: '{"text":"hello"}' }] } },
    },
  ].map((e) => JSON.stringify(e)).join('\n'))
  assert.equal(objTrace.validity, 'valid')
  const asstMsg = objTrace.messages.find((m) => m.role === 'assistant')
  assert.equal(asstMsg?.tool_calls?.[0]?.function.arguments, '{"path":"/input/a.txt"}')

  // 2. classifySubmitResult strict fallback: unknown JSON object and error JSON are arg-error, never submitted
  const mutArgs = { mutation: { path: 'a.txt', replacement: 'bad', violation: 'wrong' } }
  assert.equal(classifySubmitResult(mutArgs, false, '{"foo":"bar"}', false).status, 'arg-error')
  assert.equal(classifySubmitResult(mutArgs, false, '{"foo":"bar"}', false).mutation?.status, 'not-run')
  assert.equal(classifySubmitResult({}, false, '{"submitted":true}', true).status, 'arg-error')

  // 3. classifyMessages and summarizeSessionTools treat orphan tool results identically across ParsedTrace & SftMessage[]
  const orphanTrace = parseTrace([
    { type: 'user/message', data: { content: [{ type: 'text', text: 'hi' }] } },
    {
      type: 'assistant/message',
      data: {
        message: { content: [{ type: 'tool-call', id: 'c1', name: 'submit', arguments: '{}' }] },
      },
    },
    {
      type: 'tool/result',
      data: { message: { toolCallId: 'c1', content: [{ type: 'text', text: '{"submitted":true,"status":"submitted"}' }] } },
    },
    {
      type: 'tool/result',
      data: { message: { toolCallId: 'orphan-id', content: [{ type: 'text', text: '{"ok":true}' }] } },
    },
  ].map((e) => JSON.stringify(e)).join('\n'))
  const classified = classifyMessages(orphanTrace.messages)
  assert.equal(classified.length, 2)
  assert.equal(classified[0].submitOutcome?.status, 'submitted')
  assert.equal(classified[1].toolName, '')
  assert.equal(classified[1].isError, true)
  assert.deepEqual(summarizeSessionTools(orphanTrace), summarizeSessionTools(orphanTrace.messages))
  assert.equal(summarizeSessionTools(orphanTrace).argErrors, 1)

  // 4. buildFailureDigest classifies executeChildren sibling cancellations
  const ref = store.putJson({})
  const spec = { command: ['/bin/true'], files: { 'v.sh': 'echo /candidate\n' }, timeoutMs: 5000 }
  const vRef = storeVerifierFiles(store, spec)
  store.createRun({ id: 'dig-run', name: 'dig', configRef: ref, methodRef: ref })
  const root = createTaskNode({
    id: 'dig-root', runId: 'dig-run', parentId: null, depth: 0, key: 'root', goal: 'g',
    outputs: ['a.txt'], inputsRef: ref, interfaceRef: null, verifier: spec, verifierRef: vRef,
    verifierOrigin: 'root-oracle', feedback: 'public',
  })
  store.saveNode(root)
  store.setRunRoot('dig-run', root.id)
  for (const [id, error] of [
    ['s1', 'Error: Parallel sibling failed'],
    ['s2', 'Error: Sibling "b" requested upstream reopen'],
    ['s3', 'Error: Child "a" failed: Verifier rejected delivery'],
  ]) {
    store.saveSession({
      id, runId: 'dig-run', nodeId: root.id, role: 'worker-leaf', provider: 'm', model: 'm',
      prompt: '', assignment: '', tools: [], traceRef: null, outcome: 'failed', error, started: 1, ended: 2,
    })
  }
  store.finishRun('dig-run', 'fail')
  const digest = buildFailureDigest(store, 'dig-run')
  assert.deepEqual(digest.sessions.map((s) => s.failure), ['sibling-cancellation', 'sibling-cancellation', 'sibling-cancellation'])

  // 5. submittedDelivery continues past non-matching earlier submits & messageIdentity survives malformed JSON args
  const d1 = 'sha256:' + '1'.repeat(64)
  const d2 = 'sha256:' + '2'.repeat(64)
  const r1 = 'sha256:' + '3'.repeat(64)
  const r2 = 'sha256:' + '4'.repeat(64)
  const multiSubmitMsgs: SftMessage[] = [
    { role: 'user', content: 'go', loss_mask: 0 },
    {
      role: 'assistant', content: null, loss_mask: 1,
      tool_calls: [{ id: 's1', type: 'function', function: { name: 'submit', arguments: '{"b":1,"a":2}' } }],
    },
    { role: 'tool', tool_call_id: 's1', content: JSON.stringify({ submitted: true, deliveryRef: d1, receiptRef: r1 }), loss_mask: 0 },
    {
      role: 'assistant', content: null, loss_mask: 1,
      tool_calls: [{ id: 's2', type: 'function', function: { name: 'submit', arguments: '{"broken":' } }],
    },
    { role: 'tool', tool_call_id: 's2', content: JSON.stringify({ submitted: true, deliveryRef: d2, receiptRef: r2 }), loss_mask: 0 },
  ]
  const nodeWithD2 = { ...root, deliveryRef: d2, receiptRef: r2, feedback: 'public' as const }
  assert.equal(submittedDelivery(multiSubmitMsgs, nodeWithD2), true)
  const ident = messageIdentity(multiSubmitMsgs)
  const firstAsst = ident[1]
  const secondAsst = ident[3]
  assert.equal(firstAsst.role === 'assistant' ? firstAsst.tool_calls?.[0]?.function.arguments : null, '{"a":2,"b":1}')
  assert.equal(secondAsst.role === 'assistant' ? secondAsst.tool_calls?.[0]?.function.arguments : null, '{"broken":')
})

import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import test from 'node:test'
import { readVerifierFiles } from '../src/inputs.ts'
import { Sandbox } from '../src/sandbox.ts'
import { caseDefinition, topologicalWaves } from '../src/schema.ts'
import { Store } from '../src/store.ts'
import { runVerifier, sanityCheckVerifier, storeVerifierFiles, verifierRejectionExitCode } from '../src/verifier.ts'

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
            'if not p.exists() or p.read_text().strip() != "42":',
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

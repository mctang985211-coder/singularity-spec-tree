import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { createHash, randomUUID } from 'node:crypto'
import { chmodSync, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import { validateAtifTrajectory } from '../scripts/export-atif.mjs'
import { complete, messageIdentity, parseDshTrace, traceValidity, unwrapToolError } from '../src/export.ts'
import { startSession } from '../src/provenance.ts'
import { buildFailureDigest } from '../src/rsi.ts'
import { Store } from '../src/store.ts'

void test('offline corpus accounts for research, missing traces and held-out sessions', (t) => {
  const directory = mkdtempSync(join(tmpdir(), 'corpus-'))
  t.after(() => {
    rmSync(directory, { recursive: true, force: true })
  })
  const store = new Store(directory)
  const input = join(directory, 'manifest.json')
  const out = join(directory, 'dataset')
  const traceRef = store.putBlob(
    [
      { type: 'user/message', data: { content: [{ type: 'text', text: 'task' }] } },
      {
        type: 'assistant/message',
        data: {
          message: {
            content: [
              { type: 'reasoning', text: 'hidden' },
              { type: 'text', text: 'answer' },
            ],
          },
        },
      },
    ]
      .map((event) => JSON.stringify(event))
      .join('\n'),
  )
  const sources = ['dev', 'held'].map((family) => {
    const runId = randomUUID()
    store.createRun({ id: runId, name: family, configRef: traceRef, methodRef: traceRef })
    for (const ref of [traceRef, null]) {
      store.saveSession({
        id: randomUUID(),
        runId,
        nodeId: runId,
        role: 'research',
        provider: 'test',
        model: 'test',
        tools: [],
        prompt: '',
        assignment: '',
        traceRef: ref,
        outcome: ref ? 'completed' : 'error',
        error: null,
        started: 1,
        ended: 2,
      })
    }
    store.finishRun(runId, 'completed')
    return { directory: '.', family, runId }
  })
  store.close()
  const run = () =>
    execFileSync(process.execPath, ['scripts/corpus.mjs', input, out, '--strip-reasoning'], {
      stdio: 'pipe',
    })
  writeFileSync(input, JSON.stringify({ sources: [...sources, sources[0]], heldOut: ['held'] }))
  assert.throws(run, /Repeated run/)
  assert.equal(existsSync(out), false)
  writeFileSync(input, JSON.stringify({ sources, heldOut: ['held'] }))
  run()
  assert.match(readFileSync(join(out, 'card.json'), 'utf8'), /unverified-research-sources/)
  assert.equal(readFileSync(join(out, 'trajectories.jsonl'), 'utf8'), '')
  rmSync(out, { recursive: true })
  writeFileSync(input, JSON.stringify({ sources: [sources[0]], heldOut: [] }))
  run()
  assert.throws(run, /Output already exists/)
  const card = JSON.parse(readFileSync(join(out, 'card.json'), 'utf8')) as {
    counts: Record<string, number>
    card: { selections: Record<string, number> }[]
    digests: Record<string, string>
  }
  assert.deepEqual(card.counts, { trajectories: 2, requests: 0, sft: 0, preferences: 0 })
  assert.deepEqual(card.card[0].selections, { unjudged: 1, 'missing-trace': 1 })
  const lines = readFileSync(join(out, 'trajectories.jsonl'), 'utf8')
  assert.equal(card.digests.trajectories, 'sha256:' + createHash('sha256').update(lines).digest('hex'))
  assert.ok(!lines.includes(sources[1].runId))
  assert.ok(!lines.includes('hidden'))
  assert.ok(lines.includes('answer'))
})

void test('preferences pair matching prompts across root leaves and planner roles and drop ambiguous continuations', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'corpus-pair-'))
  t.after(() => {
    rmSync(dir, { recursive: true, force: true })
  })
  const store = new Store(dir)
  const inputsRef = store.putTextFiles('artifact', { input: 'task' })
  const verifierRef = store.putTextFiles('verifier', { check: 'test' })

  function arm(
    answer: string,
    prompt: string,
    passed: boolean,
    options: { broken?: boolean; plannerDecision?: 'commit_leaf' | 'commit_partition' } = {},
  ) {
    const runId = randomUUID()
    const deliveryRef = store.putTextFiles('artifact', { answer })
    const receiptRef = store.putJson({
      passed,
      exitCode: passed ? 0 : 10,
      timedOut: false,
      stdout: '',
      stderr: '',
      elapsedMs: 1,
      origin: 'root-oracle',
      verifierRef,
      candidateRef: deliveryRef,
    })
    store.createRun({ id: runId, name: 'task', configRef: inputsRef, methodRef: inputsRef })
    store.saveNode({
      id: runId,
      runId,
      parentId: null,
      depth: 0,
      key: 'root',
      goal: 'task',
      outputs: ['answer'],
      dependsOn: [],
      inputsRef,
      interfaceRef: null,
      verifier: { command: ['check'], files: { check: 'test' }, timeoutMs: 1000 },
      verifierRef,
      verifierOrigin: 'root-oracle',
      feedback: 'private',
      kind: 'leaf',
      state: passed ? 'passed' : 'failed',
      revision: 0,
      children: [],
      rationale: null,
      discoveredFacts: null,
      deliveryRef,
      receiptRef,
      handoffNote: null,
      error: null,
    })
    store.setRunRoot(runId, runId)

    if (options.plannerDecision) {
      const plannerTrace = store.putBlob(
        [
          { type: 'user/message', data: { content: [{ type: 'text', text: 'plan-task' }] } },
          {
            type: 'assistant/message',
            data: {
              message: {
                content: [
                  {
                    type: 'tool-call',
                    name: options.plannerDecision,
                    id: 'p1',
                    arguments: JSON.stringify({ rationale: answer }),
                  },
                ],
              },
            },
          },
          {
            type: 'tool/result',
            data: {
              message: {
                toolCallId: 'p1',
                content: [
                  {
                    type: 'text',
                    text: JSON.stringify(
                      options.plannerDecision === 'commit_leaf'
                        ? { committed: 'leaf' }
                        : { proposed: 'partition' },
                    ),
                  },
                ],
              },
            },
          },
        ]
          .map((event) => JSON.stringify(event))
          .join('\n'),
      )
      startSession(store, {
        id: randomUUID(),
        runId,
        nodeId: runId,
        role: 'planner-expand',
        provider: 'test',
        model: 'test',
        tools: [],
        prompt: 'plan',
        assignment: 'plan-task',
        traceRef: plannerTrace,
        outcome: 'completed',
        error: null,
        started: 1,
        ended: 1,
      })
    }

    const traceRef = store.putBlob(
      [
        { type: 'user/message', data: { content: [{ type: 'text', text: prompt }] } },
        {
          type: 'assistant/message',
          data: {
            message: {
              content: [
                { type: 'text', text: answer },
                { type: 'tool-call', name: 'submit', id: 'a', arguments: '{}' },
              ],
            },
          },
        },
        {
          type: 'tool/result',
          data: {
            message: {
              toolCallId: options.broken ? 'b' : 'a',
              content: [{ type: 'text', text: JSON.stringify({ submitted: true, deliveryRef }) }],
            },
          },
        },
      ]
        .map((event) => JSON.stringify(event))
        .join('\n'),
    )
    startSession(store, {
      id: randomUUID(),
      runId,
      nodeId: runId,
      role: 'worker-leaf',
      provider: 'test',
      model: 'test',
      tools: [],
      prompt,
      assignment: '',
      traceRef,
      outcome: 'completed',
      error: null,
      started: 2,
      ended: 3,
    })
    store.finishRun(runId, passed ? 'pass' : 'fail')
    return { directory: '.', family: 'task', runId }
  }

  const sources = [
    arm('yes', 'task', true, { plannerDecision: 'commit_leaf' }),
    arm('no', 'other', false),
    arm('broken', 'task', false, { broken: true }),
    arm('wrong', 'task', false, { plannerDecision: 'commit_partition' }),
    // Identical worker & planner continuations appearing under both pass and fail are ambiguous and excluded:
    arm('ambiguous', 'ambig-prompt', true, { plannerDecision: 'commit_leaf' }),
    arm('ambiguous', 'ambig-prompt', false, { plannerDecision: 'commit_leaf' }),
  ]
  store.close()
  const input = join(dir, 'manifest.json')
  writeFileSync(input, JSON.stringify({ sources, heldOut: [] }))
  execFileSync(process.execPath, ['scripts/corpus.mjs', input, join(dir, 'out')])
  const pairs = readFileSync(join(dir, 'out/preferences.jsonl'), 'utf8')
    .trim()
    .split('\n')
    .map(
      (line) =>
        JSON.parse(line) as {
          role: string
          chosen: { runId: string }
          rejected: { runId: string }
        },
    )
  const workerPair = pairs.find((pair) => pair.role === 'worker-leaf')
  const plannerPair = pairs.find((pair) => pair.role === 'planner-expand')
  assert.ok(workerPair)
  assert.ok(plannerPair)
  assert.equal(pairs.length, 2, 'ambiguous-label identical continuations must be omitted')
  assert.equal(workerPair.chosen.runId, sources[0].runId)
  assert.equal(workerPair.rejected.runId, sources[3].runId)
  assert.equal(plannerPair.chosen.runId, sources[0].runId)
  assert.equal(plannerPair.rejected.runId, sources[3].runId)
})

void test('trace identity ignores provider call IDs and preserves missing arguments', () => {
  function trace(id: string, args?: string) {
    return parseDshTrace(
      [
        { type: 'user/message', data: { content: [{ type: 'text', text: 'task' }] } },
        {
          type: 'assistant/message',
          data: {
            message: {
              content: [{ type: 'tool-call', id, name: 'submit', arguments: args }],
            },
          },
        },
        {
          type: 'tool/result',
          data: { message: { toolCallId: id, content: [{ type: 'text', text: '{}' }] } },
        },
      ]
        .map((event) => JSON.stringify(event))
        .join('\n'),
    )
  }
  const missing = trace('one')
  assert.equal(complete(missing), false)
  assert.equal(traceValidity(missing), 'malformed-tool-args')
  assert.equal(traceValidity(trace('one', '{"argv":["grep", "a" "b"]}')), 'malformed-tool-args')
  assert.equal(
    traceValidity(
      parseDshTrace(
        [
          { type: 'user/message', data: { content: [{ type: 'text', text: 'task' }] } },
          {
            type: 'assistant/message',
            data: { message: { content: [{ type: 'tool-call', id: 'c1', name: 'submit', arguments: '{}' }] } },
          },
        ]
          .map((event) => JSON.stringify(event))
          .join('\n'),
      ),
    ),
    'incomplete',
  )
  assert.ok(!JSON.stringify(missing).includes('arguments'))
  assert.equal(complete(trace('one', '{}')), true)
  assert.equal(traceValidity(trace('one', '{}')), 'valid')
  assert.deepEqual(messageIdentity(trace('one', '{}')), messageIdentity(trace('two', '{}')))
  assert.notDeepEqual(messageIdentity(trace('one', '{}')), messageIdentity(trace('two', '{"a":2}')))
})

void test('DSH ToolArgsError prefix does not hide Spec Verifier or mutation failures', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'tool-err-'))
  t.after(() => {
    rmSync(dir, { recursive: true, force: true })
  })
  const store = new Store(dir)
  const runId = randomUUID()
  const configRef = store.putJson({ dummy: true })
  const methodRef = store.putJson({ planner: '', worker: '', workerFiles: {} })
  store.createRun({ id: runId, name: 'tool-err', configRef, methodRef })
  store.saveNode({
    id: runId,
    runId,
    parentId: null,
    depth: 0,
    key: 'root',
    goal: 'g',
    outputs: ['o'],
    dependsOn: [],
    inputsRef: configRef,
    interfaceRef: null,
    verifier: { command: ['check'], files: { check: 'test' }, timeoutMs: 1000 },
    verifierRef: configRef,
    verifierOrigin: 'root-oracle',
    feedback: 'private',
    kind: 'leaf',
    state: 'failed',
    revision: 0,
    children: [],
    rationale: null,
    discoveredFacts: null,
    deliveryRef: null,
    receiptRef: null,
    handoffNote: null,
    error: null,
  })
  store.setRunRoot(runId, runId)
  const traceRef = store.putBlob(
    [
      { type: 'user/message', data: { content: [{ type: 'text', text: 'task' }] } },
      {
        type: 'assistant/message',
        data: {
          message: {
            content: [
              { type: 'tool-call', id: 'c1', name: 'submit', arguments: '{}' },
              { type: 'tool-call', id: 'c2', name: 'run_verifier', arguments: '{}' },
              { type: 'tool-call', id: 'c3', name: 'edit_file', arguments: '{}' },
            ],
          },
        },
      },
      {
        type: 'tool/result',
        data: {
          message: {
            toolCallId: 'c1',
            content: [{ type: 'text', text: 'Error: invalid arguments: Verifier accepted the mutation. Report a genuine gap.' }],
          },
        },
      },
      {
        type: 'tool/result',
        data: {
          message: {
            toolCallId: 'c2',
            content: [{ type: 'text', text: 'Error: invalid arguments: Spec Verifier failed (exit=10, timedOut=false).' }],
          },
        },
      },
      {
        type: 'tool/result',
        data: {
          message: {
            toolCallId: 'c3',
            content: [{ type: 'text', text: 'Error: invalid arguments: Target not found' }],
          },
        },
      },
    ]
      .map((event) => JSON.stringify(event))
      .join('\n'),
  )
  startSession(store, {
    id: randomUUID(),
    runId,
    nodeId: runId,
    role: 'worker-leaf',
    provider: 'test',
    model: 'test',
    tools: [],
    prompt: 'task',
    assignment: '',
    traceRef,
    outcome: 'completed',
    error: null,
    started: 1,
    ended: 2,
  })
  const digest = buildFailureDigest(store, runId)
  store.close()
  assert.equal(unwrapToolError('Error: invalid arguments: Spec Verifier failed'), 'Spec Verifier failed')
  assert.equal(digest.sessions[0]?.toolSummary.failedVerifiers, 2)
  assert.equal(digest.sessions[0]?.toolSummary.argErrors, 1)
})

void test('corpus.mjs and export-atif.mjs run cleanly on OS-read-only stores and respect excludedVerifiers', (t) => {
  const outer = mkdtempSync(join(tmpdir(), 'corpus-ro-'))
  const storeDir = join(outer, 'store')
  const dbPath = join(storeDir, 'spec-tree.sqlite')
  t.after(() => {
    if (existsSync(storeDir)) chmodSync(storeDir, 0o700)
    if (existsSync(dbPath)) chmodSync(dbPath, 0o600)
    rmSync(outer, { recursive: true, force: true })
  })

  const store = new Store(storeDir)
  const configRef = store.putJson({
    models: {
      planner: { provider: 'mock', model: 'mock-p', effort: 'high', contextTokens: 64_000, outputTokens: 4096, toolCalls: 16, wallMs: 30_000 },
      worker: { provider: 'mock', model: 'mock-w', effort: 'low', contextTokens: 64_000, outputTokens: 4096, toolCalls: 16, wallMs: 30_000 },
    },
    budget: { requests: 20, tokens: 100_000, wallMs: 60_000 },
    concurrency: 1, maxDepth: 0, maxFanout: 2, maxRevisions: 0, maxArtifactBytes: 1_000_000,
    commandMs: 5000, verifyTimeoutMs: 5000, network: false, readonly: [], env: {},
  })
  const methodRef = store.putJson({ planner: '', worker: '', workerFiles: {} })
  const vExcluded = store.putTextFiles('verifier', { 'check.sh': 'exit 0\n' }, 0o755)
  const vKept = store.putTextFiles('verifier', { 'check.sh': 'test -s /candidate/answer\n' }, 0o755)

  function seedRun(family: string, verifierRef: string, inputText: string) {
    const runId = randomUUID()
    const inputsRef = store.putTextFiles('artifact', { input: inputText })
    const deliveryRef = store.putTextFiles('artifact', { answer: inputText })
    const receiptRef = store.putJson({
      passed: true, exitCode: 0, timedOut: false, stdout: '', stderr: '', elapsedMs: 1,
      origin: 'root-oracle', verifierRef, candidateRef: deliveryRef,
    })
    store.createRun({ id: runId, name: family, configRef, methodRef })
    store.saveNode({
      id: runId, runId, parentId: null, depth: 0, key: 'root', goal: family, outputs: ['answer'], dependsOn: [],
      inputsRef, interfaceRef: null, verifier: { command: ['/bin/sh', '/verifier/check.sh'], files: { 'check.sh': 'exit 0' }, timeoutMs: 1000 },
      verifierRef, verifierOrigin: 'root-oracle', feedback: 'private', kind: 'leaf', state: 'passed', revision: 0,
      children: [], rationale: null, discoveredFacts: null, deliveryRef, receiptRef, handoffNote: 'ok', error: null,
    })
    store.setRunRoot(runId, runId)
    const traceRef = store.putBlob([
      { type: 'user/message', time: 1_700_000_000_001, data: { content: [{ type: 'text', text: family }] } },
      { type: 'assistant/message', time: 1_700_000_000_002, data: { message: { content: [{ type: 'tool-call', id: 'c1', name: 'submit', arguments: '{"handoffNote":"ok"}' }] } } },
      { type: 'tool/result', time: 1_700_000_000_003, data: { message: { toolCallId: 'c1', content: [{ type: 'text', text: JSON.stringify({ submitted: true, status: 'submitted', deliveryRef, passed: true }) }] } } },
    ].map((e) => JSON.stringify(e)).join('\n'))
    startSession(store, {
      id: randomUUID(), runId, nodeId: runId, role: 'worker-leaf', provider: 'mock', model: 'mock-w',
      tools: [], prompt: 'sys', assignment: family, traceRef, outcome: 'completed', error: null, started: 1, ended: 2,
    })
    store.finishRun(runId, 'pass')
    return { directory: 'store', family, runId }
  }

  const excludedSrc = seedRun('legacy-delivery', vExcluded, 'a')
  const keptSrc = seedRun('real-oracle', vKept, 'b')
  store.close()

  // Lock SQLite file and store directory read-only at OS level so any write fails immediately.
  chmodSync(dbPath, 0o444)
  chmodSync(storeDir, 0o555)

  const manifestPath = join(outer, 'manifest.json')
  const datasetDir = join(outer, 'dataset')
  writeFileSync(manifestPath, JSON.stringify({ heldOut: [], excludedVerifiers: [vExcluded], sources: [excludedSrc, keptSrc] }))
  execFileSync(process.execPath, ['scripts/corpus.mjs', manifestPath, datasetDir], { stdio: 'pipe' })

  const card = JSON.parse(readFileSync(join(datasetDir, 'card.json'), 'utf8')) as {
    excludedVerifiers: string[]
    counts: Record<string, number>
    card: { runId: string; excluded?: boolean; reason?: string; added: number }[]
  }
  assert.deepEqual(card.excludedVerifiers, [vExcluded])
  assert.equal(card.counts.trajectories, 1)
  assert.equal(card.counts.sft, 1)
  assert.deepEqual(
    card.card.find((c) => c.runId === excludedSrc.runId),
    { family: 'legacy-delivery', runId: excludedSrc.runId, excluded: true, reason: 'excluded-verifier', added: 0 },
  )
  assert.equal(card.card.find((c) => c.runId === keptSrc.runId)?.added, 1)

  // export-atif.mjs CLI must also read cleanly from the OS-read-only store with zero writes.
  const atifOut = join(outer, 'atif.json')
  execFileSync(process.execPath, ['scripts/export-atif.mjs', storeDir, keptSrc.runId, '--out', atifOut], { stdio: 'pipe' })
  const exported = validateAtifTrajectory(JSON.parse(readFileSync(atifOut, 'utf8')))
  assert.equal(exported.session_id, keptSrc.runId)
  assert.equal(existsSync(dbPath + '-wal'), false)
  assert.equal(existsSync(dbPath + '-shm'), false)
})

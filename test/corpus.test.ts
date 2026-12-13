import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { createHash, randomUUID } from 'node:crypto'
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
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

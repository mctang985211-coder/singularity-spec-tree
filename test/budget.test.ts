import assert from 'node:assert/strict'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:http'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test, { type TestContext } from 'node:test'
import { z } from 'zod'
import { boot } from '../src/boot.ts'
import { admitBudget, readRunBudget } from '../src/checkpoint.ts'
import { parseDshTrace } from '../src/export.ts'
import { createDshRunner, runTrackedSession, tool } from '../src/llm.ts'
import { runConfig } from '../src/schema.ts'
import { Store } from '../src/store.ts'
import { Transport } from '../src/transport.ts'

function testStore(t: TestContext) {
  const dir = mkdtempSync(join(tmpdir(), 'spec-tree-budget-'))
  const store = new Store(dir)
  t.after(() => {
    store.close()
    rmSync(dir, { recursive: true, force: true })
  })
  return store
}

void test('a changed object cannot be read under its original digest', (t) => {
  const store = testStore(t)
  const ref = store.putBlob('original')
  writeFileSync(join(store.root, 'objects', 'sha256', ref.slice(7)), 'changed')
  assert.throws(() => store.readBlob(ref), /Corrupt content reference/)
})

void test('budget reads and admission share unsettled and known usage across store connections', (t) => {
  t.mock.timers.enable({ apis: ['Date'], now: 10_000 })
  const store = testStore(t)
  const other = new Store(store.root)
  const scope = { runId: 'test-run', config: { budget: { requests: 3, tokens: 1000, wallMs: 100 } }, runStarted: 10_000 }
  const insert = store.db.prepare(
    `INSERT INTO requests(id, runId, sessionId, purpose, provider, model, started, ended, status, reservedTokens, totalTokens, requestRef)
     VALUES(?, ?, ?, 'work', 'mock', 'mock', 10000, ?, ?, ?, ?, 'test-request')`,
  )
  try {
    insert.run('known', scope.runId, 'one', 10_000, 200, 300, 100)
    insert.run('unknown', scope.runId, 'two', 10_000, 503, 200, null)
    assert.deepEqual(readRunBudget(other, scope), {
      limits: scope.config.budget,
      usage: { requests: 2, knownTokens: 100, unknownRequests: 1, committedTokens: 300, wallMs: 0 },
      remaining: { requests: 1, tokens: 700, wallMs: 100 },
    })
    assert.throws(() => { admitBudget(other, scope, 701) }, /Run budget exhausted/)
    t.mock.timers.tick(99)
    admitBudget(other, scope, 700)
    t.mock.timers.tick(1)
    assert.equal(readRunBudget(other, scope).remaining.wallMs, 0)
    assert.throws(() => { admitBudget(other, scope, 700) }, /Run budget exhausted/)

    const resumed = { ...scope, runStarted: Date.now() }
    store.transact(() => {
      admitBudget(store, resumed, 700)
      insert.run('in-flight', scope.runId, 'one', null, null, 700, null)
    })
    assert.deepEqual(readRunBudget(other, resumed).remaining, { requests: 0, tokens: 0, wallMs: 100 })
    assert.throws(() => { admitBudget(other, resumed, 0) }, /Run budget exhausted/)
    assert.equal(readRunBudget(other, resumed).usage.unknownRequests, 2)

    store.db.prepare("UPDATE requests SET totalTokens=751, ended=10100, status=200 WHERE id='in-flight'").run()
    t.mock.timers.tick(101)
    assert.deepEqual(readRunBudget(other, resumed), {
      limits: scope.config.budget,
      usage: { requests: 3, knownTokens: 851, unknownRequests: 1, committedTokens: 1051, wallMs: 101 },
      remaining: { requests: 0, tokens: -51, wallMs: -1 },
    })
  } finally {
    other.close()
  }
})

void test('native session records the exact budget assignment, tool schema, and refreshed tool result', { timeout: 20_000 }, async (t) => {
  const store = testStore(t)
  const requests: Record<string, unknown>[] = []
  const server = createServer((request, response) => {
    const chunks: Buffer[] = []
    request.on('data', (chunk: Buffer) => { chunks.push(chunk) })
    request.on('end', () => {
      requests.push(JSON.parse(Buffer.concat(chunks).toString('utf8')) as Record<string, unknown>)
      const id = `budget-call-${String(requests.length)}`
      const name = requests.length % 2 === 1 ? 'inspect_budget' : 'submit'
      const event = (choices: unknown[], usage?: unknown) =>
        `data: ${JSON.stringify({ id, object: 'chat.completion.chunk', model: 'step-5', created: 1, choices, usage })}\n\n`
      response.writeHead(200, { 'Content-Type': 'text/event-stream' })
      response.end(event([{
        index: 0,
        delta: { role: 'assistant', tool_calls: [{ index: 0, id, type: 'function', function: { name, arguments: '{}' } }] },
        finish_reason: null,
      }]) + event([{ index: 0, delta: {}, finish_reason: 'tool_calls' }], {
        prompt_tokens: 100, completion_tokens: 10, total_tokens: 110,
      }) + 'data: [DONE]\n\n')
    })
  })
  await new Promise<void>((resolve) => { server.listen(0, '127.0.0.1', resolve) })
  const address = server.address()
  assert.ok(address && typeof address !== 'string')
  t.after(() => {
    server.close()
    server.closeAllConnections()
  })
  const prevBaseUrl = process.env.SINGULARITY_SPIKE_BASE_URL
  const prevRlUrl = process.env.SINGULARITY_PLANNER_RL_BASE_URL
  delete process.env.SINGULARITY_SPIKE_BASE_URL
  delete process.env.SINGULARITY_PLANNER_RL_BASE_URL
  try {
    await assert.rejects(
      boot({ apiKey: 'loopback' }),
      /SINGULARITY_SPIKE_BASE_URL is required/,
    )
  } finally {
    if (prevBaseUrl !== undefined) process.env.SINGULARITY_SPIKE_BASE_URL = prevBaseUrl
    if (prevRlUrl !== undefined) process.env.SINGULARITY_PLANNER_RL_BASE_URL = prevRlUrl
  }
  const runtime = await boot({ baseURL: `http://127.0.0.1:${String(address.port)}/v1`, apiKey: 'loopback' })
  const transport = new Transport(runtime.ctx, store)
  try {
    const model = {
      provider: 'singularity-local', model: 'step-5', effort: 'max' as const,
      contextTokens: 100_000, outputTokens: 4096, toolCalls: 3, wallMs: 10_000,
    }
    const config = runConfig.parse({
      models: { planner: model, worker: model }, budget: { requests: 3, tokens: 100_000, wallMs: 15_000 },
    })
    const runId = 'loopback-run'
    const assignment = 'Original assignment with a frozen public contract.'
    const prompt = 'Inspect the budget and submit.'
    const completion = tool('submit', 'Complete the role.', z.strictObject({}), (_args, exec) => {
      exec.concludeTurn()
      return { submitted: true }
    })
    await runTrackedSession(store, createDshRunner(runtime.ctx, transport), {
      runId, nodeId: 'loopback-node', role: 'worker-leaf', model, config, runStarted: Date.now(),
      prompt, assignment, tools: [completion], signal: AbortSignal.timeout(15_000),
    })
    assert.equal(requests.length, 2)
    const [session] = store.listSessions(runId)
    assert.deepEqual(store.sessionUsage(runId).map((row) => ({ ...row })), [{
      id: session.id, role: session.role, outcome: 'completed', nodeId: session.nodeId, ...store.runUsage(runId),
    }])
    assert.equal(session.outcome, 'completed')
    assert.equal(session.prompt, prompt)
    assert.ok(session.assignment.startsWith(assignment + '\n\n'))
    assert.doesNotMatch(session.assignment, /committedTokens|knownTokens|remaining/)
    assert.match(session.assignment, /"budget":\{"requests":3,"tokens":100000,"wallMs":15000\}/)
    assert.match(session.assignment, /"roleLimits":{"contextTokens":100000,"outputTokens":4096,"toolCalls":3,"wallMs":10000}/)
    const storedTools = JSON.parse(session.toolsJson) as { name: string }[]
    assert.deepEqual(storedTools.map(({ name }) => name), ['submit', 'inspect_budget'])
    const wireTools = requests[0].tools as { function: { name: string } }[]
    assert.deepEqual(wireTools.map(({ function: { name } }) => name).sort(), ['inspect_budget', 'submit'])
    const wireMessages = requests[0].messages as { role: string; content: string | { text: string }[] }[]
    const wireUser = wireMessages.find(({ role }) => role === 'user')
    assert.ok(wireUser)
    assert.equal(
      typeof wireUser.content === 'string' ? wireUser.content : wireUser.content.map(({ text }) => text).join(''),
      session.assignment,
    )
    assert.ok(session.traceRef)
    const trace = parseDshTrace(store.readBlob(session.traceRef).toString('utf8'))
    assert.equal(trace.find(({ role }) => role === 'user')?.content, session.assignment)
    const result = trace.find((row) => row.role === 'tool' && row.tool_call_id === 'budget-call-1')
    assert.ok(result?.content)
    assert.match(result.content, /"knownTokens":110/)
    assert.match(result.content, /"committedTokens":110/)
    assert.match(result.content, /"requests":2,"tokens":99890/)
    assert.match(result.content, /"roleUsage":\{"toolCallsUsed":1,"toolCallsRemaining":2,"toolCallsLimit":3\}/)

    // Identical task launched with a 45-second different runStarted produces byte-identical initial messages.
    await runTrackedSession(store, createDshRunner(runtime.ctx, transport), {
      runId: 'loopback-run-2', nodeId: 'loopback-node-2', role: 'worker-leaf', model, config,
      runStarted: Date.now() - 5_000, prompt, assignment, tools: [completion],
      signal: AbortSignal.timeout(15_000),
    })
    const [secondSession] = store.listSessions('loopback-run-2')
    assert.equal(secondSession.prompt, session.prompt)
    assert.equal(secondSession.assignment, session.assignment)
    assert.deepEqual(requests[2].messages, requests[0].messages)
  } finally {
    transport.dispose()
    await runtime.dispose()
  }
})

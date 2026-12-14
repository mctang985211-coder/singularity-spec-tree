import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import type { ToolRunContext } from '@deepseek-ai/dsh-tools'
import { buildSessionSteps } from '../scripts/atif/steps.mjs'
import {
  buildAtifTrajectory,
  validateAtifTrajectory,
  type AtifTrajectory,
} from '../scripts/export-atif.mjs'
import { extractMetrics } from '../scripts/report.mjs'
import { summarizeSessionTools } from '../src/contribution.ts'
import { SpecTreeEngine } from '../src/engine.ts'
import type { SessionRequest, SessionRunner } from '../src/llm.ts'
import { sessionStarts, startSession } from '../src/provenance.ts'
import type { MethodBundle, RunConfig } from '../src/schema.ts'
import { Store } from '../src/store.ts'
import { parseTrace } from '../src/trace.ts'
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
  concurrency: 2,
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
  return {
    command: ['/runtime/python3', '/verifier/verify.py'],
    files: { 'verify.py': body },
    timeoutMs: 10_000,
  }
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
              { type: 'reasoning', text: `Thinking before ${name}` },
              {
                type: 'tool-call',
                id: callId,
                name,
                arguments: typeof args === 'string' ? args : JSON.stringify(args),
              },
            ],
            source: { model: req.model.model },
          },
          usage: { inputTokens: 100, outputTokens: 25, cacheReadTokens: 40, totalTokens: 165 },
        },
      })
      const execCtx = { signal: req.signal, concludeTurn: () => {} } as unknown as ToolRunContext
      let result: unknown
      try {
        result = await def.execute(args, execCtx)
      } catch (err) {
        traceEvents.push({
          type: 'tool/result',
          time: now++,
          data: {
            message: {
              role: 'tool',
              toolCallId: callId,
              isError: true,
              content: [{ type: 'text', text: err instanceof Error ? err.message : String(err) }],
            },
          },
        })
        throw err
      }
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

function minimalValidAtif(): AtifTrajectory {
  return {
    schema_version: 'ATIF-v1.7',
    session_id: 'run-1',
    trajectory_id: 'traj-root',
    agent: {
      name: 'spec-tree',
      version: '0.1.0',
      model_name: 'mock-model',
    },
    steps: [
      {
        step_id: 1,
        timestamp: '2026-12-13T00:00:00.000Z',
        source: 'system',
        message: 'sys',
      },
      {
        step_id: 2,
        timestamp: '2026-12-13T00:00:01.000Z',
        source: 'user',
        message: 'usr',
      },
      {
        step_id: 3,
        timestamp: '2026-12-13T00:00:02.000Z',
        source: 'agent',
        model_name: 'mock-model',
        message: '',
        reasoning_content: 'planning',
        tool_calls: [{ tool_call_id: 'c1', function_name: 'run_command', arguments: { argv: ['echo'] } }],
        observation: { results: [{ source_call_id: 'c1', content: 'ok' }] },
        metrics: { prompt_tokens: 150, completion_tokens: 20, cached_tokens: 50 },
        llm_call_count: 1,
      },
    ],
    final_metrics: {
      total_prompt_tokens: 150,
      total_completion_tokens: 20,
      total_cached_tokens: 50,
      total_steps: 3,
    },
  }
}

void test('validateAtifTrajectory enforces strict ATIF-v1.7 schema and invariants', () => {
  const valid = minimalValidAtif()
  assert.equal(validateAtifTrajectory(valid).schema_version, 'ATIF-v1.7')

  // Unknown field (extra: forbid)
  assert.throws(() => validateAtifTrajectory({ ...valid, unknown_field: 1 }))
  assert.throws(() =>
    validateAtifTrajectory({
      ...valid,
      agent: { ...valid.agent, tools: [] },
    }),
  )

  // Non-sequential step_id
  const badSeq = structuredClone(valid)
  badSeq.steps[2].step_id = 4
  assert.throws(() => validateAtifTrajectory(badSeq))

  // Invalid timestamp
  const badTime = structuredClone(valid)
  badTime.steps[0].timestamp = 'not-iso-time'
  assert.throws(() => validateAtifTrajectory(badTime))

  // Agent-only fields on user/system steps
  for (const field of ['model_name', 'reasoning_effort', 'reasoning_content', 'tool_calls', 'metrics'] as const) {
    const badUser = structuredClone(valid)
    const userStep = badUser.steps[1] as Record<string, unknown>
    userStep[field] =
      field === 'tool_calls'
        ? [{ tool_call_id: 'c', function_name: 'f', arguments: {} }]
        : field === 'metrics'
          ? { prompt_tokens: 1 }
          : 'val'
    assert.throws(() => validateAtifTrajectory(badUser), `Should reject ${field} on user step`)
  }

  // metrics and reasoning_content forbidden when llm_call_count === 0
  const zeroCallWithMetrics = structuredClone(valid)
  zeroCallWithMetrics.steps[2].llm_call_count = 0
  delete zeroCallWithMetrics.steps[2].reasoning_content
  assert.throws(() => validateAtifTrajectory(zeroCallWithMetrics))

  const zeroCallWithReasoning = structuredClone(valid)
  zeroCallWithReasoning.steps[2].llm_call_count = 0
  delete zeroCallWithReasoning.steps[2].metrics
  assert.throws(() => validateAtifTrajectory(zeroCallWithReasoning))

  const zeroCallValid = structuredClone(valid)
  zeroCallValid.steps[2].llm_call_count = 0
  delete zeroCallValid.steps[2].metrics
  delete zeroCallValid.steps[2].reasoning_content
  assert.equal(validateAtifTrajectory(zeroCallValid).steps[2].llm_call_count, 0)

  // source_call_id mismatch
  const badCallRef = structuredClone(valid)
  badCallRef.steps[2].observation = { results: [{ source_call_id: 'wrong-id', content: 'x' }] }
  assert.throws(() => validateAtifTrajectory(badCallRef))

  // prompt_tokens < cached_tokens rejected
  const badCache = structuredClone(valid)
  badCache.steps[2].metrics = { prompt_tokens: 10, completion_tokens: 5, cached_tokens: 20 }
  assert.throws(() => validateAtifTrajectory(badCache))

  // SubagentTrajectoryRef with session_id alone rejected
  const sessionOnlyRef = structuredClone(valid)
  sessionOnlyRef.steps[2].observation = {
    results: [{ source_call_id: 'c1', subagent_trajectory_ref: [{ session_id: 'run-1' }] }],
  }
  assert.throws(() => validateAtifTrajectory(sessionOnlyRef))

  // Duplicate or missing trajectory_id in subagent_trajectories
  const sub1 = structuredClone(valid)
  sub1.trajectory_id = 'sub-1'
  const sub2 = structuredClone(valid)
  sub2.trajectory_id = 'sub-1'
  assert.throws(() =>
    validateAtifTrajectory({ ...valid, subagent_trajectories: [sub1, sub2] }),
  )

  const missingSubId = structuredClone(valid)
  delete missingSubId.trajectory_id
  assert.throws(() =>
    validateAtifTrajectory({ ...valid, subagent_trajectories: [missingSubId] }),
  )

  // Dangling subagent_trajectory_ref
  const dangling = structuredClone(valid)
  dangling.steps[2].observation = {
    results: [{ source_call_id: 'c1', subagent_trajectory_ref: [{ trajectory_id: 'missing-sub' }] }],
  }
  assert.throws(() =>
    validateAtifTrajectory({ ...dangling, subagent_trajectories: [sub1] }),
  )
})

void test('multi-node Spec-Tree run exports valid ATIF-v1.7 with subagent links, repair, mutation, ablation, and zero private oracle leakage', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'atif-tree-'))
  const store = new Store(dir)
  t.after(() => {
    store.close()
    rmSync(dir, { recursive: true, force: true })
  })

  const inputsRef = store.putTextFiles('artifact', { 'spec.txt': 'Double x and format.' })
  const oracleSecretCode = 'PRIVATE_ORACLE_SECRET_CODE_XYZ'
  const oracleSecretLog = 'PRIVATE_ORACLE_STDERR_LEAK_ABC'
  const rootVerifier = pyVerifier(
    [
      'import pathlib, sys',
      `# ${oracleSecretCode}`,
      'p = pathlib.Path("/candidate/out.txt")',
      'if not p.exists() or p.read_text().strip() != "42":',
      `    sys.stderr.write("${oracleSecretLog}\\n")`,
      '    sys.exit(10)',
      'print("ORACLE_PASS")',
    ].join('\n'),
  )

  let rootIntegrateCalls = 0
  const runner = makeMockRunner(async (req, call) => {
    const node = store.getNode(req.nodeId)
    if (req.role === 'planner-expand' && node.key === 'root') {
      await call('commit_partition', {
        rationale: 'Split computation and formatting into two stages.',
        interfaces: { 'fmt.txt': 'prefix=VALUE:' },
        children: [
          { key: 'calc', goal: 'Compute 42', outputs: ['calc.txt'], dependsOn: [] },
          { key: 'fmt', goal: 'Wrap calc output', outputs: ['out.txt'], dependsOn: ['calc'] },
        ],
      })
      return
    }
    if (req.role === 'planner-verifier') {
      const key = childKeyFromAssignment(req.assignment)
      if (key === 'calc') {
        // Deliberately buggy verifier requiring wrong answer first so worker reports spec_conflict
        await call(
          'commit_verifier',
          pyVerifier(
            'import pathlib, sys\np = pathlib.Path("/candidate/calc.txt")\nif not p.exists() or p.read_text().strip() != "99": sys.exit(10)\n',
          ),
        )
      } else {
        await call(
          'commit_verifier',
          pyVerifier(
            'import pathlib, sys\np = pathlib.Path("/candidate/out.txt")\nif not p.exists() or p.read_text().strip() != "42": sys.exit(10)\n',
          ),
        )
      }
      return
    }
    if (req.role === 'planner-expand') {
      await call('commit_leaf', { rationale: 'Simple single-file step' })
      return
    }
    if (req.role === 'worker-leaf' && node.key === 'calc') {
      if (node.revision === 0) {
        // Trigger a genuine ToolArgsError (missing declared output) for unwrapped_tool_error
        try {
          await call('submit', {
            handoffNote: 'Missing calc.txt',
            mutation: { path: 'calc.txt', replacement: 'near-miss', violation: 'test' },
          })
        } catch {
          // expected ToolArgsError: Declared output is missing: calc.txt
        }
        await call('write_file', { path: '/work/calc.txt', content: '42' })
        // Public verifier rejection returns structured JSON (verifier-rejected, mutation not-run)
        const rejected = (await call('submit', {
          handoffNote: 'Try 42',
          mutation: { path: 'calc.txt', replacement: 'near-miss', violation: 'test' },
        })) as { submitted?: boolean; status?: string }
        assert.equal(rejected.submitted, false)
        assert.equal(rejected.status, 'verifier-rejected')
        await call('report_spec_conflict', {
          evidence: 'Verifier expects 99 instead of 42',
          suggestedFix: 'Check for 42',
        })
      } else {
        await call('write_file', { path: '/work/calc.txt', content: '42' })
        await submitChild(call, 'calc.txt', 'Delivered 42', '0')
      }
      return
    }
    if (req.role === 'planner-repair') {
      await call('commit_repair', {
        edits: [{ path: '/verifier/verify.py', oldText: '!= "99"', newText: '!= "42"' }],
      })
      return
    }
    if (req.role === 'worker-leaf' && node.key === 'fmt') {
      const upstream = (await call('read_file', { path: '/upstream/calc/calc.txt' })) as { text: string }
      await call('write_file', { path: '/work/out.txt', content: upstream.text.trim() })
      await submitChild(call, 'out.txt', 'Forwarded 42', 'wrong')
      return
    }
    if (req.role === 'worker-integrate') {
      rootIntegrateCalls++
      const calcFile = (await call('read_file', { path: '/children/fmt/out.txt' })) as { text: string }
      if (rootIntegrateCalls === 1) {
        // First submission fails private root oracle -> triggers retry in same session
        await call('write_file', { path: '/work/out.txt', content: '41' })
        await call('submit', { handoffNote: 'Wrong draft' })
        await call('write_file', { path: '/work/out.txt', content: calcFile.text.trim() })
        await call('submit', { handoffNote: 'Final 42' })
      }
    }
  })

  const engine = new SpecTreeEngine({ store, runner, config: TEST_CONFIG, method: EMPTY_METHOD })
  const res = await engine.run({
    name: 'atif-tree-test',
    goal: 'Produce 42 in out.txt',
    outputs: ['out.txt'],
    inputsRef,
    rootVerifier,
    rootFeedback: 'private',
  })
  assert.equal(res.verdict, 'pass')

  const ablation = {
    runId: res.runId,
    baseline: { exitCode: 0, executionError: oracleSecretLog },
    results: [
      { key: 'calc', status: 'rejected' },
      { key: 'fmt', status: 'rejected' },
    ],
  }

  const atif = buildAtifTrajectory(store, res.runId, { ablation })
  validateAtifTrajectory(atif)

  assert.equal(atif.schema_version, 'ATIF-v1.7')
  assert.equal(atif.session_id, res.runId)
  assert.ok(atif.agent.tool_definitions?.length)
  assert.equal((atif.agent.tool_definitions[0] as { type?: string }).type, 'function')
  assert.ok(atif.subagent_trajectories && atif.subagent_trajectories.length >= 8)
  assert.ok(atif.notes?.includes('subagent trajectories'))

  // Ensure zero unlinked subagents
  assert.equal(atif.extra?.unlinked_subagents, undefined)

  // Check contributions, partitions, ablation
  assert.ok(Array.isArray(atif.extra?.contributions) && atif.extra.contributions.length === 2)
  assert.ok(Array.isArray(atif.extra.partitions) && atif.extra.partitions.length === 1)
  assert.ok(atif.extra.ablation)
  const totalTraceTokens = [atif, ...(atif.subagent_trajectories ?? [])].reduce(
    (sum, traj) =>
      sum +
      traj.steps.reduce(
        (sSum, st) => sSum + (st.metrics?.prompt_tokens ?? 0) + (st.metrics?.completion_tokens ?? 0),
        0,
      ),
    0,
  )
  assert.equal(
    (atif.final_metrics?.total_prompt_tokens ?? 0) + (atif.final_metrics?.total_completion_tokens ?? 0),
    totalTraceTokens,
  )
  assert.ok(totalTraceTokens > 0)

  // Verify step extras: repair, escalation, mutation (structured not-run & rejected), unwrapped_tool_error
  const allSubs = atif.subagent_trajectories
  const allSubSteps = allSubs.flatMap((s) => s.steps)
  assert.ok(allSubSteps.some((st) => st.extra?.repair))
  assert.ok(allSubSteps.some((st) => st.extra?.escalation))
  assert.ok(allSubSteps.some((st) => typeof st.extra?.unwrapped_tool_error === 'string' && st.extra.unwrapped_tool_error.includes('Declared output is missing')))
  const mutations = allSubSteps.map((st) => st.extra?.mutation as { status?: string; reason?: string; accepted?: boolean } | undefined).filter(Boolean)
  assert.ok(mutations.some((m) => m?.status === 'not-run' && m.reason === 'arg-error' && m.accepted === false))
  assert.ok(mutations.some((m) => m?.status === 'not-run' && m.reason === 'verifier-rejected' && m.accepted === false))
  assert.ok(mutations.some((m) => m?.status === 'rejected' && m.accepted === false))
  assert.ok(
    allSubs.some(
      (s) =>
        (s.extra?.spec_tree as { specAlignment?: string } | undefined)?.specAlignment ===
        'repaired-aligned',
    ),
  )

  // Check zero private oracle leakage under default redactPrivate: true
  const serialized = JSON.stringify(atif)
  assert.equal(serialized.includes(oracleSecretCode), false)
  assert.equal(serialized.includes(oracleSecretLog), false)

  // Verify includePrivate reveals private audit details
  const unredacted = buildAtifTrajectory(store, res.runId, { ablation, redactPrivate: false })
  validateAtifTrajectory(unredacted)
  assert.ok(JSON.stringify(unredacted).includes(oracleSecretCode))
})

void test('leaf-only (maxDepth: 0) exports root worker-leaf directly and redacts rejected private oracle details', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'atif-leaf-'))
  const store = new Store(dir)
  t.after(() => {
    store.close()
    rmSync(dir, { recursive: true, force: true })
  })

  const inputsRef = store.putTextFiles('artifact', { 'in.txt': '1' })
  const secretErr = 'PRIVATE_ROOT_REJECT_SECRET'
  const rootVerifier = pyVerifier(
    `import sys\nsys.stderr.write("${secretErr}\\n")\nsys.exit(10)\n`,
  )
  const leafConfig: RunConfig = { ...TEST_CONFIG, maxDepth: 0, maxRevisions: 0 }
  const runner = makeMockRunner(async (_req, call) => {
    await call('write_file', { path: '/work/out.txt', content: 'bad' })
    await call('submit', { handoffNote: 'Attempted' })
  })

  const engine = new SpecTreeEngine({ store, runner, config: leafConfig, method: EMPTY_METHOD })
  const res = await engine.run({
    name: 'leaf-only-fail',
    goal: 'Write out.txt',
    outputs: ['out.txt'],
    inputsRef,
    rootVerifier,
    rootFeedback: 'private',
  })
  assert.equal(res.verdict, 'fail')

  const atif = buildAtifTrajectory(store, res.runId)
  validateAtifTrajectory(atif)
  assert.equal(atif.subagent_trajectories, undefined)
  assert.equal((atif.extra?.spec_tree as { role: string }).role, 'worker-leaf')
  assert.equal(atif.final_metrics?.total_steps, atif.steps.length)
  assert.equal(JSON.stringify(atif).includes(secretErr), false)
})

void test('token cache math, HTTP 503 retry pairing, compaction requests, and aborted traceRef=null handling', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'atif-tokens-'))
  const store = new Store(dir)
  t.after(() => {
    store.close()
    rmSync(dir, { recursive: true, force: true })
  })

  const runId = 'run-token-test'
  const rootId = 'node-root-token'
  const configRef = store.putJson(TEST_CONFIG)
  const methodRef = store.putJson(EMPTY_METHOD)
  const inputsRef = store.putTextFiles('artifact', { 'a.txt': 'a' })
  const verifierRef = store.putTextFiles('verifier', { 'verify.py': 'print("ok")' }, 0o755)
  const deliveryRef = store.putTextFiles('artifact', { 'out.txt': 'ok' })

  store.createRun({ id: runId, name: 'token-test', configRef, methodRef })
  store.saveNode({
    id: rootId,
    runId,
    parentId: null,
    depth: 0,
    key: 'root',
    goal: 'test',
    outputs: ['out.txt'],
    dependsOn: [],
    inputsRef,
    interfaceRef: null,
    verifier: pyVerifier('print("ok")'),
    verifierRef,
    verifierOrigin: 'root-oracle',
    feedback: 'public',
    kind: 'leaf',
    state: 'passed',
    revision: 0,
    children: [],
    rationale: 'leaf',
    discoveredFacts: null,
    deliveryRef,
    receiptRef: null,
    handoffNote: 'ok',
    error: null,
  })
  store.setRunRoot(runId, rootId)

  // Build trace with 12 assistant messages, 1 retry before step 6, and cacheReadTokens + cacheWriteTokens
  const t0 = 1_797_162_965_000
  const events: unknown[] = [
    { type: 'system/message', time: t0, data: { message: { role: 'system', content: [{ type: 'text', text: 'sys' }] } } },
    { type: 'user/message', time: t0 + 1, data: { content: [{ type: 'text', text: 'go' }] } },
    { type: 'request/header', time: t0 + 2, data: { header: { config: { model: 'mock-worker', reasoningEffort: 'low' } } } },
  ]
  const reqStmt = store.db.prepare(
    `INSERT INTO requests(id, runId, sessionId, purpose, provider, model, status, inputTokens, outputTokens, totalTokens, reservedTokens, requestRef, gatewayId, started, ended, error)
     VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
  )
  const dummyReqRef = store.putJson({ messages: [] })
  const sessionId = 'sess-12-calls'

  let expectedPromptSum = 0
  let expectedCompletionSum = 0
  let expectedCachedSum = 0

  for (let i = 0; i < 12; i++) {
    const reqStart = t0 + 100 + i * 1000
    if (i === 5) {
      // HTTP 503 retry request immediately before the 6th successful 200 call
      reqStmt.run(
        'req-503-retry',
        runId,
        sessionId,
        'work',
        'mock',
        'mock-worker',
        503,
        null,
        null,
        null,
        50_000,
        dummyReqRef,
        null,
        reqStart,
        reqStart + 150,
        '503 Upstream unavailable',
      )
      events.push({
        type: 'llm/retry',
        time: reqStart + 151,
        data: { retry: 1, failure: { code: 'SERVER', message: '503 Upstream unavailable' } },
      })
    }
    const callStart = i === 5 ? reqStart + 200 : reqStart
    const callEnd = callStart + 400
    const inputTokens = 100 + i
    const cacheReadTokens = 1000 + i * 10
    const cacheWriteTokens = i === 2 ? 250 : 0
    const outputTokens = 20 + i
    const totalTokens = inputTokens + cacheReadTokens + cacheWriteTokens + outputTokens

    expectedPromptSum += inputTokens + cacheReadTokens + cacheWriteTokens
    expectedCompletionSum += outputTokens
    expectedCachedSum += cacheReadTokens

    reqStmt.run(
      `req-200-${String(i)}`,
      runId,
      sessionId,
      'work',
      'mock',
      'mock-worker',
      200,
      inputTokens,
      outputTokens,
      totalTokens,
      40_000,
      dummyReqRef,
      `gw-${String(i)}`,
      callStart,
      callEnd,
      null,
    )
    const callId = `tc-${String(i)}`
    events.push({
      type: 'assistant/message',
      time: callEnd + 1,
      data: {
        message: {
          role: 'assistant',
          content: [
            { type: 'reasoning', text: `r${String(i)}` },
            { type: 'tool-call', id: callId, name: 'read_file', arguments: JSON.stringify({ path: '/input/a.txt' }) },
          ],
        },
        usage: {
          inputTokens,
          outputTokens,
          cacheReadTokens,
          ...(cacheWriteTokens ? { cacheWriteTokens } : {}),
          totalTokens,
        },
      },
    })
    events.push({
      type: 'tool/result',
      time: callEnd + 5,
      data: {
        message: { role: 'tool', toolCallId: callId, isError: false, content: [{ type: 'text', text: '{"text":"a"}' }] },
      },
    })
  }

  // Also add one compaction request in DB
  reqStmt.run(
    'req-compaction',
    runId,
    sessionId,
    'compaction',
    'mock',
    'mock-worker',
    200,
    50,
    10,
    60,
    5_000,
    dummyReqRef,
    null,
    t0 + 20_000,
    t0 + 20_100,
    null,
  )

  const traceRef = store.putBlob(events.map((e) => JSON.stringify(e)).join('\n') + '\n')
  store.saveSession({
    id: sessionId,
    runId,
    nodeId: rootId,
    role: 'worker-leaf',
    provider: 'mock',
    model: 'mock-worker',
    prompt: 'sys',
    assignment: 'go',
    tools: [{ name: 'read_file', description: 'read', parameters: { type: 'object' } }],
    traceRef,
    outcome: 'completed',
    error: null,
    started: t0,
    ended: t0 + 21_000,
  })
  // Aborted session with traceRef === null
  store.saveSession({
    id: 'sess-aborted-null',
    runId,
    nodeId: rootId,
    role: 'worker-leaf',
    provider: 'mock',
    model: 'mock-worker',
    prompt: 'sys',
    assignment: 'go',
    tools: [],
    traceRef: null,
    outcome: 'failed',
    error: 'Aborted before first event',
    started: t0 - 500,
    ended: t0 - 400,
  })
  store.finishRun(runId, 'pass', null)

  const atif = buildAtifTrajectory(store, runId)
  validateAtifTrajectory(atif)

  assert.equal(atif.steps.length, 14) // system + user + 12 agent steps
  assert.equal(atif.final_metrics?.total_prompt_tokens, expectedPromptSum)
  assert.equal(atif.final_metrics.total_completion_tokens, expectedCompletionSum)
  assert.equal(atif.final_metrics.total_cached_tokens, expectedCachedSum)
  const compactionTokens = Number(atif.final_metrics.extra?.compaction_tokens ?? 0)
  assert.equal(compactionTokens, 60)
  assert.equal(
    expectedPromptSum + expectedCompletionSum + compactionTokens,
    store.runUsage(runId).knownTokens,
  )

  // Step 5 (index 4, 3rd assistant call i=2) should carry cache_write_tokens = 250
  const cacheWriteStep = atif.steps[4]
  assert.equal(cacheWriteStep.metrics?.prompt_tokens, 102 + 1020 + 250)
  assert.equal(cacheWriteStep.metrics.cached_tokens, 1020)
  assert.equal(cacheWriteStep.metrics.extra?.cache_write_tokens, 250)

  // Step 8 (index 7, 6th assistant call i=5) should pair with req-200-5 and attach req-503-retry
  const retryStep = atif.steps[7]
  assert.equal(retryStep.metrics?.extra?.request_id, 'req-200-5')
  assert.equal((retryStep.metrics.extra.http_retries as { status: number }[])[0].status, 503)

  // Step 14 (index 13, 12th assistant call i=11) should pair with req-200-11 (zero off-by-one drift)
  assert.equal(atif.steps[13].metrics?.extra?.request_id, 'req-200-11')

  // Verify compaction_requests, http_retries, and omittedSessions preserved in spec_tree
  const specTree = atif.extra?.spec_tree as {
    http_retries: unknown[]
    compaction_requests: unknown[]
    omittedSessions: { sessionId: string; reason: string }[]
  }
  assert.equal(specTree.http_retries.length, 1)
  assert.equal(specTree.compaction_requests.length, 1)
  assert.deepEqual(specTree.omittedSessions, [
    {
      sessionId: 'sess-aborted-null',
      nodeId: rootId,
      role: 'worker-leaf',
      outcome: 'failed',
      reason: 'empty-trace',
    },
  ])
})

void test('malformed tool-call args and llm_call_count===0 error turns export validly, and CLI writes validated ATIF JSON', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'atif-malformed-'))
  const store = new Store(dir)
  t.after(() => {
    store.close()
    rmSync(dir, { recursive: true, force: true })
  })

  const runId = 'run-malformed'
  const rootId = 'node-malformed'
  const configRef = store.putJson(TEST_CONFIG)
  const methodRef = store.putJson(EMPTY_METHOD)
  const inputsRef = store.putTextFiles('artifact', { 'a.txt': 'a' })
  const verifierRef = store.putTextFiles('verifier', { 'verify.py': 'print("ok")' }, 0o755)
  store.createRun({ id: runId, name: 'malformed-test', configRef, methodRef })
  store.saveNode({
    id: rootId,
    runId,
    parentId: null,
    depth: 0,
    key: 'root',
    goal: 'test',
    outputs: ['out.txt'],
    dependsOn: [],
    inputsRef,
    interfaceRef: null,
    verifier: pyVerifier('print("ok")'),
    verifierRef,
    verifierOrigin: 'root-oracle',
    feedback: 'public',
    kind: 'leaf',
    state: 'failed',
    revision: 0,
    children: [],
    rationale: 'leaf',
    discoveredFacts: null,
    deliveryRef: null,
    receiptRef: null,
    handoffNote: null,
    error: 'failed',
  })
  store.setRunRoot(runId, rootId)

  const t0 = 1_797_200_000_000
  const badRaw = '{"path": "/work/out.txt", "content": '
  const malformedTrace = [
    { type: 'system/message', time: t0, data: { message: { role: 'system', content: [{ type: 'text', text: 'sys' }] } } },
    { type: 'user/message', time: t0 + 1, data: { content: [{ type: 'text', text: 'usr' }] } },
    {
      type: 'assistant/message',
      time: t0 + 2,
      data: {
        message: {
          role: 'assistant',
          content: [{ type: 'tool-call', id: 'bad-1', name: 'write_file', arguments: badRaw }],
        },
        usage: { inputTokens: 10, outputTokens: 5, totalTokens: 15 },
      },
    },
    {
      type: 'tool/result',
      time: t0 + 3,
      data: {
        message: { role: 'tool', toolCallId: 'bad-1', isError: true, content: [{ type: 'text', text: 'Error: invalid arguments: Malformed JSON' }] },
      },
    },
  ]

  const zeroCallTrace = [
    { type: 'system/message', time: t0 + 10, data: { message: { role: 'system', content: [{ type: 'text', text: 'sys' }] } } },
    { type: 'user/message', time: t0 + 11, data: { content: [{ type: 'text', text: 'usr' }] } },
    // Synthetic / failed error step without LLM output or usage -> llm_call_count: 0
    {
      type: 'assistant/message',
      time: t0 + 12,
      data: {
        message: { role: 'assistant', content: [] },
        error: { message: 'Aborted before response', code: 'ABORT' },
      },
    },
  ]

  store.saveSession({
    id: 'sess-malformed',
    runId,
    nodeId: rootId,
    role: 'worker-leaf',
    provider: 'mock',
    model: 'mock-worker',
    prompt: 'sys',
    assignment: 'usr',
    tools: [],
    traceRef: store.putBlob(malformedTrace.map((e) => JSON.stringify(e)).join('\n') + '\n'),
    outcome: 'failed',
    error: 'Malformed',
    started: t0,
    ended: t0 + 5,
  })
  store.saveSession({
    id: 'sess-zero-call',
    runId,
    nodeId: rootId,
    role: 'worker-leaf',
    provider: 'mock',
    model: 'mock-worker',
    prompt: 'sys',
    assignment: 'usr',
    tools: [],
    traceRef: store.putBlob(zeroCallTrace.map((e) => JSON.stringify(e)).join('\n') + '\n'),
    outcome: 'failed',
    error: 'Aborted',
    started: t0 + 10,
    ended: t0 + 15,
  })
  store.finishRun(runId, 'error', 'Aborted')

  const atif = buildAtifTrajectory(store, runId)
  validateAtifTrajectory(atif)

  const badCall = atif.steps[2].tool_calls?.[0]
  assert.deepEqual(badCall?.arguments, { _raw: badRaw })
  assert.equal(badCall.extra?.malformed_tool_args, true)
  assert.equal((atif.extra?.spec_tree as { traceValidity: string }).traceValidity, 'malformed-tool-args')

  const zeroSub = atif.subagent_trajectories?.find((s) => s.trajectory_id === 'sess-zero-call')
  assert.ok(zeroSub)
  const zeroStep = zeroSub.steps[2]
  assert.equal(zeroStep.llm_call_count, 0)
  assert.equal(zeroStep.metrics, undefined)
  assert.equal(zeroStep.reasoning_content, undefined)

  // Verify CLI --out execution
  const outPath = join(dir, 'cli-export.json')
  execFileSync('node', ['scripts/export-atif.mjs', dir, runId, '--out', outPath], {
    encoding: 'utf8',
  })
  const cliDoc = validateAtifTrajectory(JSON.parse(readFileSync(outPath, 'utf8')))
  assert.equal(cliDoc.session_id, runId)

  // Also test stdout mode
  const stdoutJson = execFileSync('node', ['scripts/export-atif.mjs', dir, runId], {
    encoding: 'utf8',
  })
  assert.equal(validateAtifTrajectory(JSON.parse(stdoutJson)).trajectory_id, 'sess-malformed')

  // Guard against wrong ablation path or bad store
  const abPath = join(dir, 'ab.json')
  writeFileSync(abPath, JSON.stringify([{ key: 'root', status: 'rejected' }]))
  execFileSync('node', ['scripts/export-atif.mjs', dir, runId, '--ablation', abPath, '--out', outPath])
  const cliWithAb = validateAtifTrajectory(JSON.parse(readFileSync(outPath, 'utf8')))
  assert.ok(cliWithAb.extra?.ablation)
})

void test('request_split and reopen_child subagent links resolve and cached listSessions arrays are safe', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'atif-split-reopen-'))
  const store = new Store(dir)
  t.after(() => {
    store.close()
    rmSync(dir, { recursive: true, force: true })
  })

  const inputsRef = store.putTextFiles('artifact', { 'in.txt': 'ok' })
  const rootVerifier = pyVerifier(
    'import pathlib, sys\np = pathlib.Path("/candidate/final.txt")\nif not p.exists() or p.read_text().strip() != "L2+R": sys.exit(10)\n',
  )

  let rootExpandCalls = 0
  let rootIntegrateCalls = 0
  const runner = makeMockRunner(async (req, call) => {
    const node = store.getNode(req.nodeId)
    if (req.role === 'planner-expand' && node.key === 'root') {
      rootExpandCalls++
      if (rootExpandCalls === 1) {
        await call('commit_leaf', { rationale: 'Try leaf first' })
      } else {
        await call('commit_partition', {
          rationale: 'Split after request_split',
          children: [
            { key: 'left', goal: 'Write left', outputs: ['left.txt'], dependsOn: [] },
            { key: 'right', goal: 'Write right', outputs: ['right.txt'], dependsOn: [] },
          ],
        })
      }
      return
    }
    if (req.role === 'worker-leaf' && node.key === 'root') {
      await call('request_split', { diagnostic: 'Too complex', discoveredFacts: 'Needs left and right' })
      return
    }
    if (req.role === 'planner-verifier') {
      const key = childKeyFromAssignment(req.assignment)
      if (key === 'left') {
        await call(
          'commit_verifier',
          pyVerifier(
            'import pathlib, sys\np = pathlib.Path("/candidate/left.txt")\nif not p.exists() or not p.read_text().strip().startswith("L"): sys.exit(10)\n',
          ),
        )
      } else {
        await call(
          'commit_verifier',
          pyVerifier(
            'import pathlib, sys\np = pathlib.Path("/candidate/right.txt")\nif not p.exists() or p.read_text().strip() != "R": sys.exit(10)\n',
          ),
        )
      }
      return
    }
    if (req.role === 'planner-expand') {
      await call('commit_leaf', { rationale: 'Leaf child' })
      return
    }
    if (req.role === 'worker-leaf' && node.key === 'left') {
      const val = node.revision === 0 ? 'L1' : 'L2'
      await call('write_file', { path: '/work/left.txt', content: val })
      await submitChild(call, 'left.txt', `Delivered ${val}`, 'bad')
      return
    }
    if (req.role === 'worker-leaf' && node.key === 'right') {
      await call('write_file', { path: '/work/right.txt', content: 'R' })
      await submitChild(call, 'right.txt', 'Delivered R', 'bad')
      return
    }
    if (req.role === 'planner-repair') {
      await call('commit_repair', {
        edits: [{ path: '/verifier/verify.py', oldText: '.startswith("L")', newText: '== "L2"' }],
      })
      return
    }
    if (req.role === 'worker-integrate') {
      rootIntegrateCalls++
      if (rootIntegrateCalls === 1) {
        await call('reopen_child', { childKey: 'left', evidence: 'Need L2, got L1' })
      } else {
        const l = (await call('read_file', { path: '/children/left/left.txt' })) as { text: string }
        const r = (await call('read_file', { path: '/children/right/right.txt' })) as { text: string }
        await call('write_file', { path: '/work/final.txt', content: `${l.text.trim()}+${r.text.trim()}` })
        await call('submit', { handoffNote: 'Combined L2+R' })
      }
    }
  })

  const engine = new SpecTreeEngine({ store, runner, config: TEST_CONFIG, method: EMPTY_METHOD })
  const res = await engine.run({
    name: 'split-reopen-test',
    goal: 'Produce L2+R',
    outputs: ['final.txt'],
    inputsRef,
    rootVerifier,
    rootFeedback: 'private',
  })
  assert.equal(res.verdict, 'pass')

  // Guard check: wrap listSessions/listNodes to return cached arrays and assert buildAtifTrajectory stays stable
  const cachedSessions = store.listSessions(res.runId)
  const originalOrder = cachedSessions.map((s) => s.id)
  const wrappedStore = Object.assign(Object.create(Object.getPrototypeOf(store) as object), store, {
    listSessions: () => cachedSessions,
  }) as Store

  const atif = buildAtifTrajectory(wrappedStore, res.runId)
  validateAtifTrajectory(atif)
  assert.deepEqual(
    cachedSessions.map((s) => s.id),
    originalOrder,
    'buildAtifTrajectory and exportRunTrajectories must not mutate cached listSessions arrays',
  )
  assert.equal(atif.extra?.unlinked_subagents, undefined)

  const subs = atif.subagent_trajectories ?? []
  const splitLink = subs.find((s) =>
    s.steps.some((st) => (st.extra?.escalation as { kind?: string } | undefined)?.kind === 'request_split'),
  )
  assert.ok(splitLink, 'Expected request_split escalation step')
  const reopenLink = subs.find((s) =>
    s.steps.some((st) => (st.extra?.escalation as { kind?: string } | undefined)?.kind === 'reopen_child'),
  )
  assert.ok(reopenLink, 'Expected reopen_child escalation step')
  assert.ok(
    subs.some((s) =>
      s.steps.some(
        (st) =>
          (st.extra?.repair as { childKey?: string; accepted?: boolean } | undefined)?.childKey === 'left' &&
          (st.extra?.repair as { accepted?: boolean } | undefined)?.accepted === true,
      ),
    ),
  )
})

void test('research runs without TaskNode rows export as valid ATIF-v1.7', () => {
  const dir = mkdtempSync(join(tmpdir(), 'spec-tree-atif-research-'))
  const store = new Store(dir)
  try {
    const runId = '00000000-0000-4000-8000-000000000901'
    const sessionId = '00000000-0000-4000-8000-000000000902'
    store.createRun({
      id: runId,
      name: 'rsi-research:worker',
      configRef: store.putJson(TEST_CONFIG),
      methodRef: store.putJson(EMPTY_METHOD),
    })
    const events = [
      { type: 'system/message', time: 1700000000000, data: { message: { role: 'system', content: [{ type: 'text', text: 'Research prompt' }] } } },
      { type: 'user/message', time: 1700000000010, data: { content: [{ type: 'text', text: 'Inspect /trajectories/frontier.json' }] } },
      {
        type: 'assistant/message',
        time: 1700000000050,
        data: {
          message: { role: 'assistant', content: [{ type: 'tool-call', id: 'tc-1', name: 'submit', arguments: '{"summary":"ok"}' }] },
          usage: { inputTokens: 100, outputTokens: 20, cacheReadTokens: 50, totalTokens: 170 },
        },
      },
      {
        type: 'tool/result',
        time: 1700000000060,
        data: { message: { role: 'tool', toolCallId: 'tc-1', isError: false, content: [{ type: 'text', text: '{"submitted":true}' }] } },
      },
    ]
    const traceRef = store.putBlob(Buffer.from(events.map((e) => JSON.stringify(e)).join('\n') + '\n', 'utf8'))
    store.saveSession({
      id: sessionId,
      runId,
      nodeId: runId,
      role: 'research',
      provider: 'mock',
      model: 'mock',
      prompt: 'Research prompt',
      assignment: 'Inspect /trajectories/frontier.json',
      tools: [{ name: 'submit', description: 'Submit', parameters: { type: 'object' } }],
      traceRef,
      outcome: 'completed',
      error: null,
      started: 1700000000000,
      ended: 1700000000100,
    })
    store.db
      .prepare(
        `INSERT INTO requests(id, runId, sessionId, purpose, provider, model, status, inputTokens, outputTokens, totalTokens, reservedTokens, requestRef, gatewayId, started, ended, error)
         VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(
        '00000000-0000-4000-8000-000000000903',
        runId,
        sessionId,
        'work',
        'mock',
        'mock',
        200,
        100,
        20,
        170,
        200,
        store.putJson({ messages: [] }),
        null,
        1700000000020,
        1700000000055,
        null,
      )
    store.finishRun(runId, 'completed')

    const atif = buildAtifTrajectory(store, runId)
    validateAtifTrajectory(atif)
    assert.ok(atif.agent.extra)
    assert.ok(atif.final_metrics)
    assert.equal(atif.agent.extra.role, 'research')
    assert.equal(atif.agent.extra.node_key, 'research')
    assert.equal(atif.final_metrics.total_prompt_tokens, 150)
    assert.equal(atif.final_metrics.total_completion_tokens, 20)
    assert.equal(atif.final_metrics.total_cached_tokens, 50)
  } finally {
    store.close()
    rmSync(dir, { recursive: true, force: true })
  }
})

void test('cross-consumer mutation attribution matrix agrees across ATIF, report.mjs extractMetrics, and contribution summarizeSessionTools', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'atif-matrix-'))
  const store = new Store(dir)
  t.after(() => {
    store.close()
    rmSync(dir, { recursive: true, force: true })
  })

  const mutArgs = { path: 'out.txt', replacement: 'bad.txt', violation: 'returns wrong total' }
  const candRef = `sha256:${'1'.repeat(64)}`
  const recRef = `sha256:${'2'.repeat(64)}`
  const mutRef = `sha256:${'3'.repeat(64)}`
  const mutRecRef = `sha256:${'4'.repeat(64)}`
  const mutEvidence = { candidateRef: candRef, receiptRef: recRef, mutantRef: mutRef, mutantReceiptRef: mutRecRef, ...mutArgs }
  const baseSession = { id: 'sess-m', nodeId: 'child-1', role: 'worker-leaf', model: 'mock-worker', started: 1_700_000_000_000 }
  const baseNode = { id: 'child-1', key: 'child', feedback: 'public', verifierOrigin: 'planner-spec' }

  const makeTraceJsonl = (calls: { id: string; name: string; args: unknown; result?: { text: string; isError?: boolean } }[]) => {
    const evs: unknown[] = [
      { type: 'system/message', time: 1_700_000_000_001, data: { message: { role: 'system', content: [{ type: 'text', text: 'sys' }] } } },
      { type: 'user/message', time: 1_700_000_000_002, data: { content: [{ type: 'text', text: 'usr' }] } },
    ]
    let ts = 1_700_000_000_010
    for (const c of calls) {
      evs.push({
        type: 'assistant/message',
        time: ts++,
        data: {
          message: {
            role: 'assistant',
            content: [{ type: 'tool-call', id: c.id, name: c.name, arguments: typeof c.args === 'string' ? c.args : JSON.stringify(c.args) }],
          },
          usage: { inputTokens: 10, outputTokens: 5, totalTokens: 15 },
        },
      })
      if (c.result) {
        evs.push({
          type: 'tool/result',
          time: ts++,
          data: { message: { role: 'tool', toolCallId: c.id, isError: Boolean(c.result.isError), content: [{ type: 'text', text: c.result.text }] } },
        })
      }
    }
    return evs.map((e) => JSON.stringify(e)).join('\n') + '\n'
  }

  const cases: {
    label: string
    calls: { id: string; name: string; args: unknown; result?: { text: string; isError?: boolean } }[]
    atifMutation: { status: string; accepted: boolean; reason?: string; executionError?: string; mutantRef?: string }
    metrics: { mutationChecks: number; mutationAccepted: number; mutationRejected: number; mutationErrors: number; reopenChild?: number; specConflicts?: number }
    summary: { failedVerifiers: number; verifierErrors: number; argErrors: number }
  }[] = [
    {
      label: '(a1) accepted with repairs remaining — structured JSON',
      calls: [{
        id: 'c1', name: 'submit', args: { handoffNote: 'done', mutation: mutArgs },
        result: { text: JSON.stringify({ submitted: false, status: 'mutation-accepted', passed: false, receiptRef: recRef, nextAction: 'report_spec_conflict', mutation: { ...mutEvidence, status: 'accepted', accepted: true }, feedback: 'Verifier accepted the mutation. Report a genuine gap via report_spec_conflict.' }) },
      }],
      atifMutation: { status: 'accepted', accepted: true, mutantRef: mutRef },
      metrics: { mutationChecks: 1, mutationAccepted: 1, mutationRejected: 0, mutationErrors: 0 },
      summary: { failedVerifiers: 1, verifierErrors: 0, argErrors: 0 },
    },
    {
      label: '(a2) accepted with repairs remaining — legacy text',
      calls: [{
        id: 'c1', name: 'submit', args: { handoffNote: 'done', mutation: mutArgs },
        result: { isError: true, text: 'Error: invalid arguments: Verifier accepted the mutation. Report a genuine gap via report_spec_conflict. ' + JSON.stringify(mutEvidence) },
      }],
      atifMutation: { status: 'accepted', accepted: true, mutantRef: mutRef },
      metrics: { mutationChecks: 1, mutationAccepted: 1, mutationRejected: 0, mutationErrors: 0 },
      summary: { failedVerifiers: 1, verifierErrors: 0, argErrors: 0 },
    },
    {
      label: '(b1) accepted with repair cap exhausted — structured JSON',
      calls: [{
        id: 'c1', name: 'submit', args: { handoffNote: 'done', mutation: mutArgs },
        result: { text: JSON.stringify({ submitted: false, status: 'mutation-accepted', passed: false, receiptRef: recRef, mutation: { ...mutEvidence, status: 'accepted', accepted: true }, feedback: 'Verifier accepted the mutation. Repair limit reached.' }) },
      }],
      atifMutation: { status: 'accepted', accepted: true, mutantRef: mutRef },
      metrics: { mutationChecks: 1, mutationAccepted: 1, mutationRejected: 0, mutationErrors: 0 },
      summary: { failedVerifiers: 1, verifierErrors: 0, argErrors: 0 },
    },
    {
      label: '(b2) accepted with repair cap exhausted — legacy text',
      calls: [{
        id: 'c1', name: 'submit', args: { handoffNote: 'done', mutation: mutArgs },
        result: { isError: true, text: 'Error: invalid arguments: Verifier accepted the mutation. Repair limit reached. ' + JSON.stringify(mutEvidence) },
      }],
      atifMutation: { status: 'accepted', accepted: true, mutantRef: mutRef },
      metrics: { mutationChecks: 1, mutationAccepted: 1, mutationRejected: 0, mutationErrors: 0 },
      summary: { failedVerifiers: 1, verifierErrors: 0, argErrors: 0 },
    },
    {
      label: '(c1) mutation verifier timeout/error — structured JSON',
      calls: [{
        id: 'c1', name: 'submit', args: { handoffNote: 'done', mutation: mutArgs },
        result: { text: JSON.stringify({ submitted: false, status: 'mutation-error', passed: false, receiptRef: recRef, mutation: { ...mutEvidence, status: 'error', accepted: false, executionError: 'timeout' }, feedback: 'Mutation verifier execution error: timeout.' }) },
      }],
      atifMutation: { status: 'error', accepted: false, executionError: 'timeout', mutantRef: mutRef },
      metrics: { mutationChecks: 0, mutationAccepted: 0, mutationRejected: 0, mutationErrors: 1 },
      summary: { failedVerifiers: 0, verifierErrors: 1, argErrors: 0 },
    },
    {
      label: '(c2) mutation verifier timeout/error — legacy text',
      calls: [{
        id: 'c1', name: 'submit', args: { handoffNote: 'done', mutation: mutArgs },
        result: { isError: true, text: 'Error: invalid arguments: Mutation verifier execution error: timeout ' + JSON.stringify(mutEvidence) },
      }],
      atifMutation: { status: 'error', accepted: false, executionError: 'timeout', mutantRef: mutRef },
      metrics: { mutationChecks: 0, mutationAccepted: 0, mutationRejected: 0, mutationErrors: 1 },
      summary: { failedVerifiers: 0, verifierErrors: 1, argErrors: 0 },
    },
    {
      label: '(d1) original candidate rejected before mutation ran — structured JSON',
      calls: [{
        id: 'c1', name: 'submit', args: { handoffNote: 'done', mutation: mutArgs },
        result: { text: JSON.stringify({ submitted: false, status: 'verifier-rejected', passed: false, receiptRef: recRef, exitCode: 10, timedOut: false, executionError: null, feedback: 'Spec Verifier failed (exit=10, timedOut=false).' }) },
      }],
      atifMutation: { status: 'not-run', accepted: false, reason: 'verifier-rejected' },
      metrics: { mutationChecks: 0, mutationAccepted: 0, mutationRejected: 0, mutationErrors: 0 },
      summary: { failedVerifiers: 1, verifierErrors: 0, argErrors: 0 },
    },
    {
      label: '(d2) original candidate rejected before mutation ran — legacy text',
      calls: [{
        id: 'c1', name: 'submit', args: { handoffNote: 'done', mutation: mutArgs },
        result: { isError: true, text: 'Error: invalid arguments: Spec Verifier failed (exit=10, timedOut=false).' },
      }],
      atifMutation: { status: 'not-run', accepted: false, reason: 'verifier-rejected' },
      metrics: { mutationChecks: 0, mutationAccepted: 0, mutationRejected: 0, mutationErrors: 0 },
      summary: { failedVerifiers: 1, verifierErrors: 0, argErrors: 0 },
    },
    {
      label: '(e) genuine mutation rejected (pass)',
      calls: [{
        id: 'c1', name: 'submit', args: { handoffNote: 'done', mutation: mutArgs },
        result: { text: JSON.stringify({ submitted: true, status: 'submitted', deliveryRef: candRef, passed: true, receiptRef: recRef, mutation: { ...mutEvidence, status: 'rejected', accepted: false } }) },
      }],
      atifMutation: { status: 'rejected', accepted: false, mutantRef: mutRef },
      metrics: { mutationChecks: 1, mutationAccepted: 0, mutationRejected: 1, mutationErrors: 0 },
      summary: { failedVerifiers: 0, verifierErrors: 0, argErrors: 0 },
    },
    {
      label: '(f1) missing tool result',
      calls: [{ id: 'c1', name: 'submit', args: { handoffNote: 'done', mutation: mutArgs } }],
      atifMutation: { status: 'missing-result', accepted: false },
      metrics: { mutationChecks: 0, mutationAccepted: 0, mutationRejected: 0, mutationErrors: 0 },
      summary: { failedVerifiers: 0, verifierErrors: 0, argErrors: 0 },
    },
    {
      label: '(f2) invalid tool args + failed escalation vs accepted escalation',
      calls: [
        {
          id: 'c1', name: 'submit', args: { handoffNote: 'done', mutation: mutArgs },
          result: { isError: true, text: 'Error: invalid arguments: Replacement must be a distinct, nonempty regular file.' },
        },
        {
          id: 'c2', name: 'reopen_child', args: { childKey: 'bogus', evidence: 'nope' },
          result: { isError: true, text: 'Error: invalid arguments: Unknown childKey "bogus"' },
        },
        {
          id: 'c3', name: 'report_spec_conflict', args: { evidence: 'mismatch' },
          result: { text: JSON.stringify({ escalated: 'spec_conflict' }) },
        },
      ],
      atifMutation: { status: 'not-run', accepted: false, reason: 'arg-error' },
      metrics: { mutationChecks: 0, mutationAccepted: 0, mutationRejected: 0, mutationErrors: 0, reopenChild: 0, specConflicts: 1 },
      summary: { failedVerifiers: 0, verifierErrors: 0, argErrors: 2 },
    },
  ]

  for (const tc of cases) {
    const parsed = parseTrace(makeTraceJsonl(tc.calls))
    const built = buildSessionSteps(baseSession, baseNode, TEST_CONFIG, [], parsed, true, null)
    assert.ok(built, tc.label)
    const submitStep = built.steps.find((s) => s.tool_calls?.some((c) => c.function_name === 'submit'))
    const mut = submitStep?.extra?.mutation as Record<string, unknown> | undefined
    assert.ok(mut, `${tc.label}: missing ATIF step.extra.mutation`)
    assert.equal(mut.status, tc.atifMutation.status, tc.label)
    assert.equal(mut.accepted, tc.atifMutation.accepted, tc.label)
    if (tc.atifMutation.reason !== undefined) assert.equal(mut.reason, tc.atifMutation.reason, tc.label)
    if (tc.atifMutation.executionError !== undefined) assert.equal(mut.executionError, tc.atifMutation.executionError, tc.label)
    if (tc.atifMutation.mutantRef !== undefined) assert.equal(mut.mutantRef, tc.atifMutation.mutantRef, tc.label)

    const traceMap = new Map([['sess-m', parsed]])
    for (const metrics of [
      extractMetrics([{ sessionId: 'sess-m', nodeId: 'child-1', messages: parsed.messages }], 'root-0', 'fail', traceMap),
      extractMetrics([{ nodeId: 'child-1', messages: parsed.messages }], 'root-0', 'fail'),
    ]) {
      assert.equal(metrics.mutationChecks, tc.metrics.mutationChecks, tc.label)
      assert.equal(metrics.mutationAccepted, tc.metrics.mutationAccepted, tc.label)
      assert.equal(metrics.mutationRejected, tc.metrics.mutationRejected, tc.label)
      assert.equal(metrics.mutationErrors, tc.metrics.mutationErrors, tc.label)
      if (tc.metrics.reopenChild !== undefined) assert.equal(metrics.reopenChild, tc.metrics.reopenChild, tc.label)
      if (tc.metrics.specConflicts !== undefined) assert.equal(metrics.specConflicts, tc.metrics.specConflicts, tc.label)
    }

    for (const summary of [summarizeSessionTools(parsed), summarizeSessionTools(parsed.messages)]) {
      assert.equal(summary.failedVerifiers, tc.summary.failedVerifiers, tc.label)
      assert.equal(summary.verifierErrors, tc.summary.verifierErrors, tc.label)
      assert.equal(summary.argErrors, tc.summary.argErrors, tc.label)
    }
  }

  // End-to-end check through buildAtifTrajectory on a multi-outcome session stored in SQLite
  const runId = '00000000-0000-4000-8000-000000000950'
  const rootId = 'node-matrix-root'
  const childId = 'node-matrix-child'
  const cfgRef = store.putJson(TEST_CONFIG)
  const methRef = store.putJson(EMPTY_METHOD)
  const inRef = store.putTextFiles('artifact', { 'in.txt': '1' })
  const verRef = store.putTextFiles('verifier', { 'v.py': 'print("ok")' }, 0o755)
  store.createRun({ id: runId, name: 'matrix', configRef: cfgRef, methodRef: methRef })
  store.saveNode({
    id: rootId, runId, parentId: null, depth: 0, key: 'root', goal: 'g', outputs: ['out.txt'], dependsOn: [],
    inputsRef: inRef, interfaceRef: null, verifier: pyVerifier('print("ok")'), verifierRef: verRef,
    verifierOrigin: 'root-oracle', feedback: 'public', kind: 'composite', state: 'failed', revision: 0,
    children: [childId], rationale: null, discoveredFacts: null, deliveryRef: null, receiptRef: null, handoffNote: null, error: null,
  })
  store.saveNode({
    id: childId, runId, parentId: rootId, depth: 1, key: 'c', goal: 'c', outputs: ['out.txt'], dependsOn: [],
    inputsRef: inRef, interfaceRef: null, verifier: pyVerifier('print("ok")'), verifierRef: verRef,
    verifierOrigin: 'planner-spec', feedback: 'public', kind: 'leaf', state: 'failed', revision: 0,
    children: [], rationale: null, discoveredFacts: null, deliveryRef: null, receiptRef: null, handoffNote: null, error: null,
  })
  store.setRunRoot(runId, rootId)
  const combinedCalls = [
    cases[2].calls[0], // (b1) repair-cap-exhausted accepted
    { ...cases[4].calls[0], id: 'c2' }, // (c1) mutation-error timeout
    { ...cases[6].calls[0], id: 'c3' }, // (d1) verifier-rejected not-run
    { ...cases[8].calls[0], id: 'c4' }, // (e) genuine mutation rejected
    { ...cases[9].calls[0], id: 'c5' }, // (f1) missing-result
  ]
  store.saveSession({
    id: 'sess-matrix-child', runId, nodeId: childId, role: 'worker-leaf', provider: 'mock', model: 'mock-worker',
    prompt: 'sys', assignment: 'usr', tools: [], traceRef: store.putBlob(makeTraceJsonl(combinedCalls)),
    outcome: 'failed', error: null, started: 1_700_000_000_000, ended: 1_700_000_000_200,
  })
  store.finishRun(runId, 'error', 'aborted')
  const atif = validateAtifTrajectory(buildAtifTrajectory(store, runId))
  const mutStatuses = atif.steps
    .map((s) => (s.extra?.mutation as { status?: string } | undefined)?.status)
    .filter(Boolean)
  assert.deepEqual(mutStatuses, ['accepted', 'error', 'not-run', 'rejected', 'missing-result'])
})

void test('single-pass traceRef reads and parentSessionId causal linking survive scrambled timestamps and legacy fallback', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'atif-single-pass-'))
  const store = new Store(dir)
  t.after(() => {
    store.close()
    rmSync(dir, { recursive: true, force: true })
  })

  const inputsRef = store.putTextFiles('artifact', { 'in.txt': '42' })
  const rootVerifier = pyVerifier('import pathlib, sys\nif pathlib.Path("/candidate/out.txt").read_text().strip() != "42": sys.exit(10)\n')
  const runner = makeMockRunner(async (req, call) => {
    const node = store.getNode(req.nodeId)
    if (req.role === 'planner-expand' && node.key === 'root') {
      await call('commit_partition', {
        rationale: 'Split two dependent children for causal linking verification',
        children: [
          { key: 'step1', goal: 'Write 42', outputs: ['s1.txt'], dependsOn: [] },
          { key: 'step2', goal: 'Forward 42', outputs: ['s2.txt'], dependsOn: ['step1'] },
        ],
      })
      return
    }
    if (req.role === 'planner-verifier') {
      const key = childKeyFromAssignment(req.assignment)
      const body = key === 'step1'
        ? 'import pathlib, sys\np = pathlib.Path("/candidate/s1.txt")\nif not p.exists() or p.read_text().strip() != "99": sys.exit(10)\n'
        : 'import pathlib, sys\np = pathlib.Path("/candidate/s2.txt")\nif not p.exists() or p.read_text().strip() != "42": sys.exit(10)\n'
      await call('commit_verifier', pyVerifier(body))
      return
    }
    if (req.role === 'planner-expand') {
      await call('commit_leaf', { rationale: 'leaf' })
      return
    }
    if (req.role === 'worker-leaf' && node.key === 'step1') {
      await call('write_file', { path: '/work/s1.txt', content: '42' })
      if (node.revision === 0) {
        await call('report_spec_conflict', { evidence: 'expects 99', suggestedFix: 'expect 42' })
      } else {
        await submitChild(call, 's1.txt', 'wrote 42', '0')
      }
      return
    }
    if (req.role === 'worker-leaf' && node.key === 'step2') {
      const up = (await call('read_file', { path: '/upstream/step1/s1.txt' })) as { text: string }
      await call('write_file', { path: '/work/s2.txt', content: up.text.trim() })
      await submitChild(call, 's2.txt', 'forwarded 42', '0')
      return
    }
    if (req.role === 'planner-repair') {
      await call('commit_repair', { edits: [{ path: '/verifier/verify.py', oldText: '!= "99"', newText: '!= "42"' }] })
      return
    }
    const child = (await call('read_file', { path: '/children/step2/s2.txt' })) as { text: string }
    await call('write_file', { path: '/work/out.txt', content: child.text })
    await call('submit', { handoffNote: 'integrated' })
  })

  const res = await new SpecTreeEngine({ store, runner, config: TEST_CONFIG, method: EMPTY_METHOD }).run({
    name: 'causal-single-pass',
    goal: 'Write 42 to out.txt',
    outputs: ['out.txt'],
    inputsRef,
    rootVerifier,
    rootFeedback: 'private',
  })
  assert.equal(res.verdict, 'pass', res.error ?? undefined)

  const sessions = store.listSessions(res.runId)
  assert.ok(sessions.length >= 7)
  const traceRefList = sessions.map((s) => s.traceRef).filter((r): r is string => r !== null)
  assert.equal(new Set(traceRefList).size, sessions.length, 'each session should have a distinct traceRef')

  // 1. Spy on store.readBlob and assert EVERY session traceRef is read EXACTLY ONCE during buildAtifTrajectory
  const readCounts = new Map<string, number>()
  const spiedStore = Object.assign(Object.create(Object.getPrototypeOf(store) as object), store, {
    readBlob(ref: string) {
      readCounts.set(ref, (readCounts.get(ref) ?? 0) + 1)
      return store.readBlob(ref)
    },
  }) as Store
  const atif = validateAtifTrajectory(buildAtifTrajectory(spiedStore, res.runId))
  for (const ref of traceRefList) {
    assert.equal(readCounts.get(ref), 1, `Expected traceRef ${ref} to be read exactly once, got ${String(readCounts.get(ref))}`)
  }

  // 2. Verify persisted parentSessionId links every subagent directly onto its causal parent step
  const starts = sessionStarts(store, res.runId)
  const step1NodeId = res.nodes.find((n) => n.key === 'step1')?.id
  const repairSession = sessions.find((s) => s.role === 'planner-repair')
  const workerRev0 = sessions.find((s) => s.nodeId === step1NodeId && s.role === 'worker-leaf' && (starts.get(s.id)?.revision ?? 0) === 0)
  const workerRev1 = sessions.find((s) => s.nodeId === step1NodeId && s.role === 'worker-leaf' && starts.get(s.id)?.revision === 1)
  assert.ok(repairSession && workerRev0 && workerRev1)
  assert.equal(starts.get(repairSession.id)?.parentSessionId, workerRev0.id)
  assert.equal(starts.get(workerRev1.id)?.parentSessionId, repairSession.id)
  assert.equal(atif.extra?.unlinked_subagents, undefined)

  const linkedChildrenOf = (doc: AtifTrajectory, trajId: string) => {
    const t = [doc, ...(doc.subagent_trajectories ?? [])].find((item) => item.trajectory_id === trajId)
    return t?.steps.flatMap((st) => st.observation?.results.flatMap((r) => r.subagent_trajectory_ref?.map((ref) => ref.trajectory_id) ?? []) ?? []) ?? []
  }
  assert.ok(linkedChildrenOf(atif, workerRev0.id).includes(repairSession.id))
  assert.ok(linkedChildrenOf(atif, repairSession.id).includes(workerRev1.id))

  // 3. Invert sessions.started timestamps so timestamp heuristics cannot work: parentSessionId must STILL link 100%!
  const origStarts = sessions.map((s) => ({ id: s.id, started: s.started }))
  store.transact(() => {
    sessions.forEach((s, i) => {
      store.db.prepare('UPDATE sessions SET started=? WHERE id=?').run(1_700_000_000_000 - i * 10_000, s.id)
    })
  })
  const scrambledAtif = validateAtifTrajectory(buildAtifTrajectory(store, res.runId))
  assert.equal(scrambledAtif.extra?.unlinked_subagents, undefined)
  assert.ok(linkedChildrenOf(scrambledAtif, workerRev0.id).includes(repairSession.id))
  assert.ok(linkedChildrenOf(scrambledAtif, repairSession.id).includes(workerRev1.id))

  // 4. Restore timestamps and NULL out parentSessionId to verify legacy fallback still links cleanly
  store.transact(() => {
    for (const { id, started } of origStarts) {
      store.db.prepare('UPDATE sessions SET started=? WHERE id=?').run(started, id)
    }
    store.db.prepare('UPDATE session_start SET parentSessionId=NULL').run()
  })
  const legacyAtif = validateAtifTrajectory(buildAtifTrajectory(store, res.runId))
  assert.equal(legacyAtif.extra?.unlinked_subagents, undefined)
  assert.ok(linkedChildrenOf(legacyAtif, workerRev0.id).includes(repairSession.id))
  assert.ok(linkedChildrenOf(legacyAtif, repairSession.id).includes(workerRev1.id))
})

void test('redacts private non-JSON submit errors and receiptRef-only JSON in observation results, without over-redacting public root nodes', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'atif-redact-obs-'))
  const store = new Store(dir)
  t.after(() => {
    store.close()
    rmSync(dir, { recursive: true, force: true })
  })

  const secretRef = `sha256:${'a'.repeat(64)}`
  const rawRootReceipt = {
    passed: false,
    exitCode: 10,
    timedOut: false,
    stdout: 'ORACLE_STDOUT_SECRET',
    stderr: 'ORACLE_STDERR_SECRET',
    executionError: 'ORACLE_EXEC_SECRET',
    elapsedMs: 5,
    origin: 'root-oracle',
    verifierRef: `sha256:${'b'.repeat(64)}`,
    candidateRef: `sha256:${'c'.repeat(64)}`,
  }
  const baseSession = { id: 'sess-priv', nodeId: 'root-priv', role: 'worker-leaf', model: 'mock-worker', started: 1_700_000_000_000 }
  const privNode = { id: 'root-priv', key: 'root', feedback: 'private', verifierOrigin: 'root-oracle' }

  const evs: unknown[] = [
    { type: 'system/message', time: 1_700_000_000_001, data: { message: { role: 'system', content: [{ type: 'text', text: 'sys' }] } } },
    { type: 'user/message', time: 1_700_000_000_002, data: { content: [{ type: 'text', text: 'usr' }] } },
    {
      type: 'assistant/message',
      time: 1_700_000_000_010,
      data: {
        message: { role: 'assistant', content: [{ type: 'tool-call', id: 'c-kw', name: 'submit', arguments: '{"handoffNote":"a"}' }] },
        usage: { inputTokens: 10, outputTokens: 5, totalTokens: 15 },
      },
    },
    {
      type: 'tool/result',
      time: 1_700_000_000_011,
      data: { message: { role: 'tool', toolCallId: 'c-kw', isError: true, content: [{ type: 'text', text: 'Error: invalid arguments: Private oracle failed: SECRET_KEYWORD_LEAK' }] } },
    },
    {
      type: 'assistant/message',
      time: 1_700_000_000_020,
      data: {
        message: { role: 'assistant', content: [{ type: 'tool-call', id: 'c-sec', name: 'submit', arguments: '{"handoffNote":"b"}' }] },
        usage: { inputTokens: 10, outputTokens: 5, totalTokens: 15 },
      },
    },
    {
      type: 'tool/result',
      time: 1_700_000_000_021,
      data: { message: { role: 'tool', toolCallId: 'c-sec', isError: true, content: [{ type: 'text', text: 'crash: ORACLE_STDERR_SECRET' }] } },
    },
    {
      type: 'assistant/message',
      time: 1_700_000_000_030,
      data: {
        message: { role: 'assistant', content: [{ type: 'tool-call', id: 'c-ref', name: 'submit', arguments: '{"handoffNote":"c"}' }] },
        usage: { inputTokens: 10, outputTokens: 5, totalTokens: 15 },
      },
    },
    {
      type: 'tool/result',
      time: 1_700_000_000_031,
      data: { message: { role: 'tool', toolCallId: 'c-ref', isError: false, content: [{ type: 'text', text: JSON.stringify({ submitted: true, status: 'submitted', passed: true, receiptRef: secretRef }) }] } },
    },
    {
      type: 'assistant/message',
      time: 1_700_000_000_040,
      data: {
        message: { role: 'assistant', content: [{ type: 'tool-call', id: 'c-benign', name: 'submit', arguments: '{"handoffNote":"d"}' }] },
        usage: { inputTokens: 10, outputTokens: 5, totalTokens: 15 },
      },
    },
    {
      type: 'tool/result',
      time: 1_700_000_000_041,
      data: { message: { role: 'tool', toolCallId: 'c-benign', isError: true, content: [{ type: 'text', text: 'Error: invalid arguments: Declared output is missing: out.txt' }] } },
    },
  ]

  const parsed = parseTrace(evs.map((e) => JSON.stringify(e)).join('\n') + '\n')
  const redacted = buildSessionSteps(baseSession, privNode, TEST_CONFIG, [], parsed, true, rawRootReceipt)
  assert.ok(redacted)

  const kwRes = redacted.steps[2].observation?.results[0]
  assert.equal(kwRes?.content, '[REDACTED: private root oracle error]')
  assert.equal(redacted.steps[2].extra?.unwrapped_tool_error, '[REDACTED: private root oracle error]')

  const secRes = redacted.steps[3].observation?.results[0]
  assert.equal(secRes?.content, '[REDACTED: private root oracle error]')
  assert.equal(redacted.steps[3].extra?.unwrapped_tool_error, '[REDACTED: private root oracle error]')

  const refRes = redacted.steps[4].observation?.results[0]
  assert.ok(refRes?.content)
  assert.equal(refRes.content.includes(secretRef), false)
  assert.deepEqual(JSON.parse(refRes.content), { submitted: true, status: 'submitted', passed: true })

  const benignRes = redacted.steps[5].observation?.results[0]
  assert.ok(benignRes?.content?.includes('Declared output is missing: out.txt'))

  const unredacted = buildSessionSteps(baseSession, privNode, TEST_CONFIG, [], parsed, false, rawRootReceipt)
  assert.ok(unredacted)
  assert.ok(unredacted.steps[2].observation?.results[0].content?.includes('SECRET_KEYWORD_LEAK'))
  assert.ok(unredacted.steps[4].observation?.results[0].content?.includes(secretRef))

  // Public delivery-only root-oracle node must not be misclassified as private in trajectory.mjs
  const runId = '00000000-0000-4000-8000-000000000970'
  const rootId = 'node-public-root'
  const errMsg = 'verifier check failed: missing out.txt'
  store.createRun({ id: runId, name: 'public-root', configRef: store.putJson(TEST_CONFIG), methodRef: store.putJson(EMPTY_METHOD) })
  store.saveNode({
    id: rootId, runId, parentId: null, depth: 0, key: 'root', goal: 'g', outputs: ['out.txt'], dependsOn: [],
    inputsRef: store.putTextFiles('artifact', { 'in.txt': '1' }), interfaceRef: null,
    verifier: pyVerifier('print("ok")'), verifierRef: store.putTextFiles('verifier', { 'verify.py': 'print("ok")' }, 0o755),
    verifierOrigin: 'root-oracle', feedback: 'public', kind: 'leaf', state: 'failed', revision: 0,
    children: [], rationale: 'leaf', discoveredFacts: null, deliveryRef: null, receiptRef: null, handoffNote: null, error: errMsg,
  })
  store.setRunRoot(runId, rootId)
  store.saveSession({
    id: 'sess-pub-root', runId, nodeId: rootId, role: 'worker-leaf', provider: 'mock', model: 'mock-worker',
    prompt: 'sys', assignment: 'usr', tools: [],
    traceRef: store.putBlob(evs.slice(0, 4).map((e) => JSON.stringify(e)).join('\n') + '\n'),
    outcome: 'failed', error: errMsg, started: 1_700_000_000_000, ended: 1_700_000_000_100,
  })
  store.finishRun(runId, 'error', errMsg)

  const pubAtif = validateAtifTrajectory(buildAtifTrajectory(store, runId, { redactPrivate: true }))
  const pubSpec = pubAtif.extra?.spec_tree as { error: string; nodeError?: string; runError?: string }
  assert.equal(pubSpec.error, errMsg)
  assert.equal(pubSpec.nodeError, errMsg)
  assert.equal(pubSpec.runError, errMsg)
})

void test('multi-tool assistant step attaches child subagent_trajectory_ref to the exact commit_partition tool_call_id', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'atif-multitool-link-'))
  const store = new Store(dir)
  t.after(() => {
    store.close()
    rmSync(dir, { recursive: true, force: true })
  })

  const runId = '00000000-0000-4000-8000-000000000971'
  const rootId = 'node-mt-root'
  const childId = 'node-mt-child'
  const inRef = store.putTextFiles('artifact', { 'in.txt': '1' })
  const verRef = store.putTextFiles('verifier', { 'verify.py': 'print("ok")' }, 0o755)
  const delivRef = store.putTextFiles('artifact', { 'out.txt': 'ok' })
  const recRef = store.putJson({
    passed: true, exitCode: 0, timedOut: false, stdout: '', stderr: '', elapsedMs: 1,
    origin: 'root-oracle', verifierRef: verRef, candidateRef: delivRef,
  })
  const childDelivRef = store.putTextFiles('artifact', { 'sub.txt': 'ok' })
  const childRecRef = store.putJson({
    passed: true, exitCode: 0, timedOut: false, stdout: '', stderr: '', elapsedMs: 1,
    origin: 'planner-spec', verifierRef: verRef, candidateRef: childDelivRef,
  })
  store.createRun({ id: runId, name: 'multitool', configRef: store.putJson(TEST_CONFIG), methodRef: store.putJson(EMPTY_METHOD) })
  store.saveNode({
    id: rootId, runId, parentId: null, depth: 0, key: 'root', goal: 'g', outputs: ['out.txt'], dependsOn: [],
    inputsRef: inRef, interfaceRef: null, verifier: pyVerifier('print("ok")'), verifierRef: verRef,
    verifierOrigin: 'root-oracle', feedback: 'private', kind: 'composite', state: 'passed', revision: 0,
    children: [childId], rationale: 'split', discoveredFacts: null, deliveryRef: delivRef, receiptRef: recRef, handoffNote: 'ok', error: null,
  })
  store.saveNode({
    id: childId, runId, parentId: rootId, depth: 1, key: 'sub', goal: 'sub', outputs: ['sub.txt'], dependsOn: [],
    inputsRef: inRef, interfaceRef: null, verifier: pyVerifier('print("ok")'), verifierRef: verRef,
    verifierOrigin: 'planner-spec', feedback: 'public', kind: 'leaf', state: 'passed', revision: 0,
    children: [], rationale: 'leaf', discoveredFacts: null, deliveryRef: childDelivRef, receiptRef: childRecRef, handoffNote: 'ok', error: null,
  })
  store.setRunRoot(runId, rootId)

  const t0 = 1_700_000_000_000
  const rootTrace = [
    { type: 'system/message', time: t0, data: { message: { role: 'system', content: [{ type: 'text', text: 'sys' }] } } },
    { type: 'user/message', time: t0 + 1, data: { content: [{ type: 'text', text: 'usr' }] } },
    {
      type: 'assistant/message',
      time: t0 + 2,
      data: {
        message: {
          role: 'assistant',
          content: [
            { type: 'tool-call', id: 'tc-partition', name: 'commit_partition', arguments: JSON.stringify({ rationale: 'split', children: [{ key: 'sub', goal: 'sub', outputs: ['sub.txt'], dependsOn: [] }] }) },
            { type: 'tool-call', id: 'tc-budget', name: 'inspect_budget', arguments: '{}' },
          ],
        },
        usage: { inputTokens: 20, outputTokens: 10, totalTokens: 30 },
      },
    },
    {
      type: 'tool/result',
      time: t0 + 3,
      data: { message: { role: 'tool', toolCallId: 'tc-partition', isError: false, content: [{ type: 'text', text: JSON.stringify({ proposed: 'partition', children: ['sub'] }) }] } },
    },
    {
      type: 'tool/result',
      time: t0 + 4,
      data: { message: { role: 'tool', toolCallId: 'tc-budget', isError: false, content: [{ type: 'text', text: JSON.stringify({ remainingRequests: 50 }) }] } },
    },
  ]
  const simpleTrace = (start: number) => [
    { type: 'system/message', time: start, data: { message: { role: 'system', content: [{ type: 'text', text: 'sys' }] } } },
    { type: 'user/message', time: start + 1, data: { content: [{ type: 'text', text: 'usr' }] } },
    {
      type: 'assistant/message',
      time: start + 2,
      data: {
        message: { role: 'assistant', content: [{ type: 'tool-call', id: 'tc-ok', name: 'submit', arguments: '{"handoffNote":"done"}' }] },
        usage: { inputTokens: 10, outputTokens: 5, totalTokens: 15 },
      },
    },
    {
      type: 'tool/result',
      time: start + 3,
      data: { message: { role: 'tool', toolCallId: 'tc-ok', isError: false, content: [{ type: 'text', text: '{"submitted":true,"status":"submitted","passed":true}' }] } },
    },
  ]

  startSession(store, {
    id: 'sess-root-expand', runId, nodeId: rootId, role: 'planner-expand', provider: 'mock', model: 'mock-planner',
    prompt: 'sys', assignment: 'usr', tools: [], traceRef: store.putBlob(rootTrace.map((e) => JSON.stringify(e)).join('\n') + '\n'),
    outcome: 'completed', error: null, started: t0, ended: t0 + 10,
  })
  startSession(store, {
    id: 'sess-child-verifier', runId, nodeId: rootId, role: 'planner-verifier', provider: 'mock', model: 'mock-planner',
    prompt: 'sys', assignment: 'Child contract\n{"key":"sub"}', tools: [], traceRef: store.putBlob(simpleTrace(t0 + 20).map((e) => JSON.stringify(e)).join('\n') + '\n'),
    outcome: 'completed', error: null, started: t0 + 20, ended: t0 + 30,
  }, undefined, { childKey: 'sub', revision: 0 }, 'sess-root-expand')
  startSession(store, {
    id: 'sess-child-worker', runId, nodeId: childId, role: 'worker-leaf', provider: 'mock', model: 'mock-worker',
    prompt: 'sys', assignment: 'usr', tools: [], traceRef: store.putBlob(simpleTrace(t0 + 40).map((e) => JSON.stringify(e)).join('\n') + '\n'),
    outcome: 'completed', error: null, started: t0 + 40, ended: t0 + 50,
  }, undefined, undefined, 'sess-root-expand')
  store.finishRun(runId, 'pass', null)

  const checkAttachments = (label: string) => {
    const atif = validateAtifTrajectory(buildAtifTrajectory(store, runId))
    assert.equal(atif.extra?.unlinked_subagents, undefined, label)
    const results = atif.steps[2].observation?.results ?? []
    const partRes = results.find((r) => r.source_call_id === 'tc-partition')
    const budgetRes = results.find((r) => r.source_call_id === 'tc-budget')
    assert.ok(partRes && budgetRes, label)
    const partRefs = (partRes.subagent_trajectory_ref ?? []).map((r) => r.trajectory_id).sort()
    assert.deepEqual(partRefs, ['sess-child-verifier', 'sess-child-worker'], label)
    assert.equal(budgetRes.subagent_trajectory_ref, undefined, label)
  }

  checkAttachments('primary parentSessionId path')

  store.db.prepare('UPDATE session_start SET parentSessionId=NULL').run()
  checkAttachments('legacy fallback path')
})

void test('second missing-result submit on the same step does not overwrite an earlier valid mutation outcome', () => {
  const mutArgs = { path: 'out.txt', replacement: 'bad.txt', violation: 'wrong value' }
  const candRef = `sha256:${'1'.repeat(64)}`
  const recRef = `sha256:${'2'.repeat(64)}`
  const mutRef = `sha256:${'3'.repeat(64)}`
  const mutRecRef = `sha256:${'4'.repeat(64)}`
  const baseSession = { id: 'sess-multi-sub', nodeId: 'child-1', role: 'worker-leaf', model: 'mock-worker', started: 1_700_000_000_000 }
  const baseNode = { id: 'child-1', key: 'child', feedback: 'public', verifierOrigin: 'planner-spec' }

  const evs = [
    { type: 'system/message', time: 1_700_000_000_001, data: { message: { role: 'system', content: [{ type: 'text', text: 'sys' }] } } },
    { type: 'user/message', time: 1_700_000_000_002, data: { content: [{ type: 'text', text: 'usr' }] } },
    {
      type: 'assistant/message',
      time: 1_700_000_000_010,
      data: {
        message: {
          role: 'assistant',
          content: [
            { type: 'tool-call', id: 'sub-1', name: 'submit', arguments: JSON.stringify({ handoffNote: 'first', mutation: mutArgs }) },
            { type: 'tool-call', id: 'sub-2', name: 'submit', arguments: JSON.stringify({ handoffNote: 'second', mutation: mutArgs }) },
          ],
        },
        usage: { inputTokens: 10, outputTokens: 5, totalTokens: 15 },
      },
    },
    {
      type: 'tool/result',
      time: 1_700_000_000_011,
      data: {
        message: {
          role: 'tool',
          toolCallId: 'sub-1',
          isError: false,
          content: [{
            type: 'text',
            text: JSON.stringify({
              submitted: true,
              status: 'submitted',
              deliveryRef: candRef,
              passed: true,
              receiptRef: recRef,
              mutation: { candidateRef: candRef, receiptRef: recRef, mutantRef: mutRef, mutantReceiptRef: mutRecRef, ...mutArgs, status: 'rejected', accepted: false },
            }),
          }],
        },
      },
    },
  ]

  const parsed = parseTrace(evs.map((e) => JSON.stringify(e)).join('\n') + '\n')
  const built = buildSessionSteps(baseSession, baseNode, TEST_CONFIG, [], parsed, true, null)
  assert.ok(built)
  const mut = built.steps[2].extra?.mutation as { status?: string; accepted?: boolean; mutantRef?: string } | undefined
  assert.ok(mut)
  assert.equal(mut.status, 'rejected')
  assert.equal(mut.accepted, false)
  assert.equal(mut.mutantRef, mutRef)
})

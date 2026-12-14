import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import type { ToolRunContext } from '@deepseek-ai/dsh-tools'
import { buildAtifTrajectory } from '../scripts/export-atif.mjs'
import { SpecTreeEngine } from '../src/engine.ts'
import { rootEvidence } from '../src/evidence.ts'
import { exportRunTrajectories, writeSftJsonl } from '../src/export.ts'
import { RoleOutputLimit, SessionError, type SessionRequest, type SessionRunner } from '../src/llm.ts'
import { recoverStagedPartition } from '../src/partition.ts'
import { sessionStarts } from '../src/provenance.ts'
import { buildFailureDigest, compareMethodRuns, proposeMethod } from '../src/rsi.ts'
import { partitionDraft, verifierReceipt, type MethodBundle, type RunConfig } from '../src/schema.ts'
import { Store } from '../src/store.ts'
import { readRunTraces } from '../src/trace.ts'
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

const EMPTY_METHOD: MethodBundle = {
  planner: '',
  worker: '',
  workerFiles: {},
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
      if (!def) throw new Error(`Mock runner called unknown tool "${name}" (available: ${[...toolMap.keys()].join(', ')})`)
      const callId = `call-${String(step)}`
      traceEvents.push({
        type: 'assistant/message',
        data: {
          message: {
            role: 'assistant',
            content: [
              { type: 'reasoning', text: `Executing ${name}` },
              { type: 'tool-call', id: callId, name, arguments: typeof args === 'string' ? args : JSON.stringify(args) },
            ],
          },
        },
      })
      const execCtx = {
        signal: req.signal,
        concludeTurn: () => {},
      } as unknown as ToolRunContext
      let result: unknown
      try {
        result = await def.execute(args, execCtx)
      } catch (err) {
        traceEvents.push({
          type: 'tool/result',
          data: {
            message: {
              role: 'tool',
              toolCallId: callId,
              content: [{ type: 'text', text: err instanceof Error ? err.message : String(err) }],
            },
          },
        })
        throw err
      }
      traceEvents.push({
        type: 'tool/result',
        data: {
          message: {
            role: 'tool',
            toolCallId: callId,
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

function makeTempStore() {
  const dir = mkdtempSync(join(tmpdir(), 'spec-tree-etest-'))
  return {
    dir,
    store: new Store(dir),
    cleanup: () => {
      rmSync(dir, { recursive: true, force: true })
    },
  }
}

const pyVerifier = (body: string) => ({
  command: ['/runtime/python3', '/verifier/verify.py'],
  files: { 'verify.py': body },
  timeoutMs: 10_000,
})

const childKeyFromAssignment = (assignment: string): string => {
  const head = assignment.split('Upstream contracts')[0] ?? assignment
  const match = /"key": "([^"]+)"/.exec(head)
  assert.ok(match, `Missing child key in assignment:\n${assignment}`)
  return match[1]
}

const exactTextVerifier = (relFile: string, expected: string) =>
  pyVerifier(
    `import pathlib, sys\np = pathlib.Path("/candidate/${relFile}")\nif not p.is_file() or p.read_text().strip() != ${JSON.stringify(expected)}:\n    sys.exit(10)\n`,
  )

void test('1. Direct commit_leaf passes private root oracle and exports valid SFT JSONL', async () => {
  const { dir, store, cleanup } = makeTempStore()
  try {
    const inputsRef = store.putTextFiles('artifact', { 'nums.json': '[10, 20, 12]\n' })
    const runner = makeMockRunner(async (req, call) => {
      if (req.role === 'planner-expand') {
        await call('commit_leaf', { rationale: 'Trivial sum fits one deep leaf.' })
      } else if (req.role === 'worker-leaf') {
        assert.equal(req.tools.some((t) => t.name === 'run_verifier'), false, 'private oracle must be hidden')
        await call('write_file', { path: '/work/sum.txt', content: '42\n' })
        await call('submit', { handoffNote: 'Computed sum=42.' })
      }
    })

    const engine = new SpecTreeEngine({ store, runner, config: TEST_CONFIG, method: EMPTY_METHOD })
    const res = await engine.run({
      name: 'sum-leaf',
      goal: 'Sum /input/nums.json into sum.txt',
      outputs: ['sum.txt'],
      inputsRef,
      rootFeedback: 'private',
      rootVerifier: pyVerifier(
        'import json, pathlib\ns = sum(json.loads(pathlib.Path("/input/nums.json").read_text()))\nassert int(pathlib.Path("/candidate/sum.txt").read_text().strip()) == s\n',
      ),
    })

    assert.equal(res.verdict, 'pass')
    assert.equal(res.nodes.length, 1)
    assert.equal(res.nodes[0].kind, 'leaf')
    assert.equal(rootEvidence(store, res.runId).receipt.passed, true)

    const sftPath = join(dir, 'sft.jsonl')
    const stats = writeSftJsonl(store, [res.runId], sftPath, { eligibleOnly: true })
    assert.equal(stats.total, 2)
    assert.equal(stats.eligible, 2)
    assert.equal(stats.localPassRootFailSessions, 0)
    const lines = readFileSync(sftPath, 'utf8').trim().split('\n').map((l) => JSON.parse(l) as Record<string, unknown>)
    assert.equal(lines.length, 2)
    assert.equal(lines[0].specAlignment, 'aligned')
    const msgs = lines[0].messages as { role: string; loss_mask: number }[]
    assert.equal(msgs.find((m) => m.role === 'system')?.loss_mask, 0)
    assert.equal(msgs.find((m) => m.role === 'assistant')?.loss_mask, 1)
    assert.equal(msgs.find((m) => m.role === 'tool')?.loss_mask, 0)
  } finally {
    store.close()
    cleanup()
  }
})

void test('2. An independent Worker starts during deeper planning and later waves wait for verified deliveries', async () => {
  const { store, cleanup } = makeTempStore()
  try {
    const inputsRef = store.putTextFiles('artifact', { 'base.txt': '5\n' })
    const timeline: string[] = []
    const nestedAuthorStarted = Promise.withResolvers<undefined>()
    const independentWorkerStarted = Promise.withResolvers<undefined>()

    const runner = makeMockRunner(async (req, call) => {
      const node = store.getNode(req.nodeId)
      timeline.push(`${req.role}:${node.key}`)

      if (req.role === 'planner-expand' && node.key === 'root') {
        await assert.rejects(call('commit_partition', {
          rationale: 'Reject prose in paths before freezing the partition',
          children: [
            { key: 'ingest', goal: 'Ingest', outputs: ['suite/store/store.py with storage primitives and ingest CLI'] },
            { key: 'query', goal: 'Query', outputs: ['suite/store/store.py query command'] },
          ],
        }), /one slash-separated relative path/)
        assert.equal(store.getNode(node.id).partitionDraft, undefined)
        await call('commit_partition', {
          rationale: 'Split into producer-a, dependent consumer-b, and parallel part-c',
          interfaces: { 'contract.md': 'Values are plain decimal integers.\n' },
          children: [
            { key: 'part-a', goal: 'Compute 2 * base into a.txt', outputs: ['a.txt'], dependsOn: [] },
            { key: 'part-b', goal: 'Compute a + 3 from /upstream/part-a/a.txt into b.txt', outputs: ['b.txt'], dependsOn: ['part-a'] },
            { key: 'part-c', goal: 'Compute base * base into c.txt', outputs: ['c.txt'], dependsOn: [] },
          ],
        })
      } else if (req.role === 'planner-verifier') {
        const key = childKeyFromAssignment(req.assignment)
        if (node.key === 'part-c') {
          if (key === 'left') {
            nestedAuthorStarted.resolve(undefined)
            let timer: ReturnType<typeof setTimeout> | undefined
            try {
              await Promise.race([
                independentWorkerStarted.promise,
                new Promise<never>((_, reject) => {
                  timer = setTimeout(() => {
                    reject(new Error('Independent Worker was blocked by the nested author'))
                  }, 5_000)
                }),
              ])
            } finally {
              clearTimeout(timer)
            }
            timeline.push('left-author-released')
          }
          await call('commit_verifier', exactTextVerifier(`${key}.txt`, key === 'left' ? '20' : '5'))
        } else if (key === 'part-a') {
          await assert.rejects(
            () => call('commit_verifier', pyVerifier('print("/candidate ok")\n')),
            /Rubber-stamp verifier rejected/,
          )
          await assert.rejects(
            () => call('commit_verifier', pyVerifier('import sys; _="/candidate/a.txt"; sys.exit(17)\n')),
            /unexpected verifier exit 17/,
          )
          await call('commit_verifier', pyVerifier(
            'import pathlib, sys\nbase = int(pathlib.Path("/input/base.txt").read_text().strip())\np = pathlib.Path("/candidate/a.txt")\ntry:\n    assert int(p.read_text().strip()) == base * 2\nexcept Exception:\n    sys.exit(10)\n',
          ))
        } else if (key === 'part-b') {
          await call('commit_verifier', pyVerifier(
            'import pathlib, sys\ntry:\n    a = int(pathlib.Path("/assembled/a.txt").read_text().strip())\n    b = int(pathlib.Path("/assembled/b.txt").read_text().strip())\n    assert b == a + 3\nexcept Exception:\n    sys.exit(10)\n',
          ))
        } else {
          await call('commit_verifier', pyVerifier(
            'import pathlib, sys\nbase = int(pathlib.Path("/input/base.txt").read_text().strip())\np = pathlib.Path("/candidate/c.txt")\ntry:\n    assert int(p.read_text().strip()) == base * base\nexcept Exception:\n    sys.exit(10)\n',
          ))
        }
      } else if (req.role === 'planner-expand') {
        if (node.key === 'part-c') {
          await call('commit_partition', {
            rationale: 'Compute the two additive terms independently',
            children: [
              { key: 'left', goal: 'Write four times base', outputs: ['left.txt'] },
              { key: 'right', goal: 'Write base', outputs: ['right.txt'] },
            ],
          })
        } else {
          await call('commit_leaf', { rationale: `Leaf ${node.key}` })
        }
      } else if (req.role === 'worker-leaf') {
        if (node.key === 'part-a') {
          await nestedAuthorStarted.promise
          timeline.push('independent-worker-started')
          independentWorkerStarted.resolve(undefined)
          await call('write_file', { path: '/work/a.txt', content: '10\n' })
        } else if (node.key === 'part-b') {
          const siblings = store.listNodes(req.runId)
          assert.equal(siblings.find((sibling) => sibling.key === 'part-a')?.state, 'passed')
          const up = (await call('read_file', { path: '/upstream/part-a/a.txt' })) as { text: string }
          const v = Number(up.text.trim()) + 3
          await call('write_file', { path: '/work/b.txt', content: `${String(v)}\n` })
        } else {
          assert.ok(node.key === 'left' || node.key === 'right')
          await call('write_file', { path: `/work/${node.key}.txt`, content: node.key === 'left' ? '20' : '5' })
        }
        const check = (await call('run_verifier', {})) as { passed: boolean; executionError: string | null }
        assert.equal(check.executionError, null)
        assert.equal(check.passed, true)
        await submitChild(call, node.outputs[0], `Delivered ${node.key}`)
      } else if (req.role === 'worker-integrate') {
        if (node.key === 'part-c') {
          const left = (await call('read_file', { path: '/children/left/left.txt' })) as { text: string }
          const right = (await call('read_file', { path: '/children/right/right.txt' })) as { text: string }
          await call('write_file', { path: '/work/c.txt', content: String(Number(left.text) + Number(right.text)) })
          await submitChild(call, 'c.txt', 'Integrated part-c')
          timeline.push('part-c-integrated')
          return
        }
        const b = (await call('read_file', { path: '/children/part-b/b.txt' })) as { text: string }
        const c = (await call('read_file', { path: '/children/part-c/c.txt' })) as { text: string }
        const total = Number(b.text.trim()) + Number(c.text.trim())
        await call('write_file', { path: '/work/final.txt', content: `${String(total)}\n` })
        await call('submit', { handoffNote: `Integrated final=${String(total)}` })
      }
    })

    const engine = new SpecTreeEngine({ store, runner, config: TEST_CONFIG, method: EMPTY_METHOD })
    const res = await engine.run({
      name: 'async-dag',
      goal: 'Produce (2*base + 3) + base^2 in final.txt',
      outputs: ['final.txt'],
      inputsRef,
      rootFeedback: 'private',
      rootVerifier: pyVerifier(
        'import pathlib\nassert int(pathlib.Path("/candidate/final.txt").read_text().strip()) == 38\n',
      ),
    })

    assert.equal(res.verdict, 'pass', res.error ?? undefined)
    assert.ok(timeline.indexOf('planner-verifier:part-c') < timeline.indexOf('independent-worker-started'))
    assert.ok(timeline.indexOf('independent-worker-started') < timeline.indexOf('left-author-released'))
    assert.ok(timeline.indexOf('worker-leaf:part-a') < timeline.indexOf('planner-expand:part-b'))
    assert.ok(timeline.indexOf('planner-expand:part-b') < timeline.indexOf('worker-leaf:part-b'))
    assert.ok(timeline.indexOf('part-c-integrated') < timeline.indexOf('worker-integrate:root'))
    assert.equal(timeline.at(-1), 'worker-integrate:root')
  } finally {
    store.close()
    cleanup()
  }
})

void test('3. CEGAR spec_conflict triggers local repair with frozen interfaces and Planner Method', async () => {
  const { store, cleanup } = makeTempStore()
  try {
    const inputsRef = store.putTextFiles('artifact', { 'spec.txt': 'lowercase_only\n' })
    const runner = makeMockRunner(async (req, call) => {
      const node = store.getNode(req.nodeId)
      if (req.role === 'planner-expand' && node.key === 'root') {
        await call('commit_partition', {
          rationale: 'Split into formatter and tagger',
          interfaces: { 'base.md': 'frozen shared contract\n' },
          children: [
            { key: 'formatter', goal: 'Format greeting according to /input/spec.txt into msg.txt', outputs: ['msg.txt'], dependsOn: [] },
            { key: 'tagger', goal: 'Write tag "v1" into tag.txt', outputs: ['tag.txt'], dependsOn: [] },
          ],
        })
      } else if (req.role === 'planner-verifier') {
        const key = childKeyFromAssignment(req.assignment)
        if (key === 'formatter') {
          await call('commit_verifier', exactTextVerifier('msg.txt', 'HELLO'))
        } else {
          await call('commit_verifier', exactTextVerifier('tag.txt', 'v1'))
        }
      } else if (req.role === 'planner-expand') {
        await call('commit_leaf', { rationale: 'leaf' })
      } else if (req.role === 'planner-repair') {
        assert.match(req.assignment, /The verifier must accept lowercase output/)
        const edits = [{ path: '/verifier/verify.py', oldText: '"HELLO"', newText: '"hello"' }]
        const repairTool = req.tools.find((t) => t.name === 'commit_repair')
        assert.ok(repairTool)
        await assert.rejects(
          Promise.resolve().then(() =>
            repairTool.execute('{"edits":[]}}', { signal: req.signal, concludeTurn: () => {} } as unknown as ToolRunContext),
          ),
          /Call commit_repair again with a corrected JSON object/,
        )
        await assert.rejects(call('commit_repair', {
          edits,
          interfaces: { 'wrong.txt': 'replacement' },
          goal: 'Overwrite the Worker task',
        }), /Unrecognized key/)
        await assert.rejects(call('commit_repair', {
          edits: [...edits, { path: 'verify.py', oldText: 'missing', newText: 'irrelevant' }],
        }), /edits\[1\]\.oldText/)
        await assert.rejects(call('commit_repair', {
          edits: [{ path: 'verify.py', oldText: 'p', newText: 'q' }],
        }), /exactly one literal match/)
        assert.match(req.assignment, /lowercase_only/)
        const replay = await call('commit_repair', { edits }) as {
          originalReceiptRef: string
          replayReceiptRef: string
          replayPassed: boolean
        }
        assert.equal(replay.replayPassed, true)
        const original = store.readJson(replay.originalReceiptRef, verifierReceipt)
        const corrected = store.readJson(replay.replayReceiptRef, verifierReceipt)
        assert.equal(original.passed, false)
        assert.equal(corrected.candidateRef, original.candidateRef)
      } else if (req.role === 'worker-leaf' && node.key === 'formatter') {
        if (node.revision === 0) {
          await call('write_file', { path: '/work/msg.txt', content: 'hello\n' })
          const rejected = await call('run_verifier', {}) as { passed: boolean }
          assert.equal(rejected.passed, false)
          await call('report_spec_conflict', {
            evidence: '/input/spec.txt requires lowercase_only, but /verifier asserts "HELLO".',
            suggestedFix: 'Assert lowercase "hello" instead of "HELLO".',
          })
        } else {
          assert.match(req.assignment, /Restored Work/)
          assert.match(node.workerDraftRef ?? '', /^sha256:/)
          const draft = await call('read_file', { path: '/work/msg.txt' }) as { text: string }
          assert.equal(draft.text.trim(), 'hello')
          const verified = await call('run_verifier', {}) as { passed: boolean; nextAction: string }
          assert.equal(verified.passed, true)
          assert.match(verified.nextAction, /Submit/)
          await submitChild(call, 'msg.txt', 'Delivered lowercase hello after spec repair.')
        }
      } else if (req.role === 'worker-leaf' && node.key === 'tagger') {
        await call('write_file', { path: '/work/tag.txt', content: 'v1\n' })
        await submitChild(call, 'tag.txt', 'Delivered v1.')
      } else if (req.role === 'worker-integrate') {
        const msg = ((await call('read_file', { path: '/children/formatter/msg.txt' })) as { text: string }).text.trim()
        const tag = ((await call('read_file', { path: '/children/tagger/tag.txt' })) as { text: string }).text.trim()
        await call('write_file', { path: '/work/out.txt', content: `${msg}:${tag}\n` })
        await call('submit', { handoffNote: 'Combined.' })
      }
    })

    const engine = new SpecTreeEngine({
      store,
      runner,
      config: TEST_CONFIG,
      method: { ...EMPTY_METHOD, planner: 'The verifier must accept lowercase output' },
    })
    const res = await engine.run({
      name: 'cegar-repair',
      goal: 'Output hello:v1 into out.txt',
      outputs: ['out.txt'],
      inputsRef,
      rootFeedback: 'private',
      rootVerifier: pyVerifier(
        'import pathlib\nassert pathlib.Path("/candidate/out.txt").read_text().strip() == "hello:v1"\n',
      ),
    })

    assert.equal(res.verdict, 'pass', res.error ?? undefined)
    const fmt = res.nodes.find((n) => n.key === 'formatter')
    assert.equal(fmt?.revision, 1)
    assert.equal(fmt.workerDraftRef, undefined)
    const exported = exportRunTrajectories(store, res.runId)
    assert.ok(exported.some((e) => e.nodeKey === 'formatter' && e.specAlignment === 'repaired-aligned'))
    const partitionRow = exported.find((e) => e.nodeKey === 'root' && e.role === 'planner-expand')
    assert.ok(partitionRow)
    assert.equal(partitionRow.sftEligible, true)
    assert.equal(partitionRow.childRevisions, 1)
    assert.deepEqual(
      exported.filter((e) => e.nodeKey === 'formatter' && e.role === 'worker-leaf').map(({ sftEligible }) => sftEligible),
      [false, true],
    )
    assert.deepEqual(
      exported.filter((e) => e.role === 'planner-repair').map(({ sftEligible }) => sftEligible),
      [true],
    )
  } finally {
    store.close()
    cleanup()
  }
})

void test('4. ADaPT request_split dynamically deepens an optimistic leaf using discovered facts', async () => {
  const { store, cleanup } = makeTempStore()
  try {
    const inputsRef = store.putTextFiles('artifact', { 'parts.json': '{"a": 7, "b": 8}\n' })
    let rootExpands = 0

    const runner = makeMockRunner(async (req, call) => {
      const node = store.getNode(req.nodeId)
      if (req.role === 'planner-expand' && node.key === 'root') {
        rootExpands++
        if (rootExpands === 1) {
          await call('commit_leaf', { rationale: 'Try shallow single leaf first.' })
        } else {
          assert.match(req.assignment, /two independent keys a and b/)
          assert.equal(req.tools.some((t) => t.name === 'commit_leaf'), false, 'forced partition hides commit_leaf')
          assert.doesNotMatch(req.prompt, /commit_leaf/)
          await call('commit_partition', {
            rationale: 'Deepen into sub-a and sub-b based on discoveredFacts',
            interfaces: {},
            children: [
              { key: 'sub-a', goal: 'Write a*2 into a.txt', outputs: ['a.txt'], dependsOn: [] },
              { key: 'sub-b', goal: 'Write b*3 into b.txt', outputs: ['b.txt'], dependsOn: [] },
            ],
          })
        }
      } else if (req.role === 'planner-verifier') {
        const key = childKeyFromAssignment(req.assignment)
        await call(
          'commit_verifier',
          key === 'sub-a' ? exactTextVerifier('a.txt', '14') : exactTextVerifier('b.txt', '24'),
        )
      } else if (req.role === 'planner-expand') {
        await call('commit_leaf', { rationale: 'leaf' })
      } else if (req.role === 'worker-leaf' && node.key === 'root') {
        await call('request_split', {
          diagnostic: 'Needs separate handling for a and b subsystems.',
          discoveredFacts: '/input/parts.json contains two independent keys a and b.',
        })
      } else if (req.role === 'worker-leaf' && node.key === 'sub-a') {
        await call('write_file', { path: '/work/a.txt', content: '14\n' })
        await submitChild(call, 'a.txt', '14')
      } else if (req.role === 'worker-leaf' && node.key === 'sub-b') {
        await call('write_file', { path: '/work/b.txt', content: '24\n' })
        await submitChild(call, 'b.txt', '24')
      } else if (req.role === 'worker-integrate') {
        const a = Number(((await call('read_file', { path: '/children/sub-a/a.txt' })) as { text: string }).text.trim())
        const b = Number(((await call('read_file', { path: '/children/sub-b/b.txt' })) as { text: string }).text.trim())
        await call('write_file', { path: '/work/res.txt', content: `${String(a + b)}\n` })
        await call('submit', { handoffNote: '38' })
      }
    })

    const engine = new SpecTreeEngine({ store, runner, config: TEST_CONFIG, method: EMPTY_METHOD })
    const res = await engine.run({
      name: 'adapt-split',
      goal: 'Compute 2a + 3b into res.txt',
      outputs: ['res.txt'],
      inputsRef,
      rootFeedback: 'private',
      rootVerifier: pyVerifier('import pathlib\nassert pathlib.Path("/candidate/res.txt").read_text().strip() == "38"\n'),
    })
    assert.equal(res.verdict, 'pass', res.error ?? undefined)
    assert.equal(rootExpands, 2)
    assert.equal(res.nodes.length, 3)
    const exported = exportRunTrajectories(store, res.runId)
    assert.deepEqual(
      exported.filter((e) => e.nodeKey === 'root' && e.role === 'planner-expand').map(({ sftEligible }) => sftEligible),
      [false, true],
    )
    assert.deepEqual(
      exported.filter((e) => e.nodeKey === 'root' && e.role === 'worker-leaf').map(({ sftEligible }) => sftEligible),
      [false],
    )
  } finally {
    store.close()
    cleanup()
  }
})

void test('5. Integration reopen_child repairs weak child verifier, invalidates downstream sibling, and succeeds', async () => {
  const { store, cleanup } = makeTempStore()
  try {
    const inputsRef = store.putTextFiles('artifact', { 'x.txt': '4\n' })
    let childBRuns = 0
    let integrations = 0

    const runner = makeMockRunner(async (req, call) => {
      const node = store.getNode(req.nodeId)
      if (req.role === 'planner-expand' && node.key === 'root') {
        await call('commit_partition', {
          rationale: 'Split producer -> consumer',
          interfaces: {},
          children: [
            { key: 'prod', goal: 'Write even integer >= 4 to p.txt', outputs: ['p.txt'], dependsOn: [] },
            { key: 'cons', goal: 'Write p + 1 into c.txt', outputs: ['c.txt'], dependsOn: ['prod'] },
          ],
        })
      } else if (req.role === 'planner-verifier') {
        const key = childKeyFromAssignment(req.assignment)
        if (key === 'prod') {
          await call('commit_verifier', pyVerifier(
            'import pathlib, sys\ntry:\n    v = int(pathlib.Path("/candidate/p.txt").read_text().strip())\n    assert v >= 4\nexcept Exception:\n    sys.exit(10)\n',
          ))
        } else {
          await call('commit_verifier', pyVerifier(
            'import pathlib, sys\ntry:\n    p = int(pathlib.Path("/upstream/prod/p.txt").read_text().strip())\n    c = int(pathlib.Path("/candidate/c.txt").read_text().strip())\n    assert c == p + 1\nexcept Exception:\n    sys.exit(10)\n',
          ))
        }
      } else if (req.role === 'planner-expand') {
        await call('commit_leaf', { rationale: 'leaf' })
      } else if (req.role === 'planner-repair') {
        await assert.rejects(call('commit_repair', {
          edits: [{ path: 'verify.py', oldText: 'assert v >= 4', newText: 'assert v > 3' }],
        }), /still accepts the reopened delivery/)
        await call('commit_repair', {
          edits: [
            { path: 'verify.py', oldText: 'assert v >= 4', newText: 'assert v == 8' },
          ],
        })
      } else if (req.role === 'worker-leaf' && node.key === 'prod') {
        if (node.revision > 0) {
          assert.match(req.assignment, /unverified files from an earlier attempt/)
          assert.equal(node.deliveryRef, null)
          assert.equal(node.receiptRef, null)
          assert.equal(node.handoffNote, null)
          assert.equal(((await call('read_file', { path: '/work/p.txt' })) as { text: string }).text, '4\n')
          assert.equal(((await call('run_verifier', {})) as { passed: boolean }).passed, false)
        }
        await call('write_file', { path: '/work/p.txt', content: node.revision === 0 ? '4\n' : '8\n' })
        await submitChild(call, 'p.txt', `prod rev ${String(node.revision)}`)
      } else if (req.role === 'worker-leaf' && node.key === 'cons') {
        childBRuns++
        if (childBRuns > 1) {
          assert.match(req.assignment, /current mounted dependencies and verifier are authoritative/)
          assert.equal(node.deliveryRef, null)
          assert.equal(node.receiptRef, null)
          assert.equal(((await call('read_file', { path: '/work/c.txt' })) as { text: string }).text, '5\n')
          const stale = (await call('run_verifier', {})) as { passed: boolean; exitCode: number }
          assert.equal(stale.passed, false)
          assert.equal(stale.exitCode, 10, 'old consumer must fail against the changed producer')
        }
        const p = Number(((await call('read_file', { path: '/upstream/prod/p.txt' })) as { text: string }).text.trim())
        await call('write_file', { path: '/work/c.txt', content: `${String(p + 1)}\n` })
        await submitChild(call, 'c.txt', `cons=${String(p + 1)}`)
      } else if (req.role === 'worker-integrate') {
        integrations++
        if (integrations > 1) {
          assert.equal(node.deliveryRef, null, 'root must integrate before its private verification')
          assert.equal(node.receiptRef, null)
          assert.equal(((await call('read_file', { path: '/work/repair-note.txt' })) as { text: string }).text, 'keep this local work')
        }
        const c = Number(((await call('read_file', { path: '/children/cons/c.txt' })) as { text: string }).text.trim())
        if (c !== 9) {
          await call('write_file', { path: '/work/repair-note.txt', content: 'keep this local work' })
          await assert.rejects(call('reopen_child', {
            childKey: 'absent', evidence: 'invalid target must not capture work',
          }), /Unknown childKey/)
          assert.equal(store.getNode(node.id).workerDraftRef, undefined)
          await call('run_command', { argv: ['ln', '-s', 'repair-note.txt', '/work/repair-link'] })
          await assert.rejects(call('reopen_child', {
            childKey: 'prod', evidence: 'capture must reject a symlink instead of dropping it',
          }), /Could not save the repair draft: Symlink output is not permitted/)
          assert.equal(store.getNode(node.id).workerDraftRef, undefined)
          await call('run_command', { argv: ['rm', '/work/repair-link'] })
          await call('reopen_child', {
            childKey: 'prod',
            evidence: `prod delivered 4 so cons produced ${String(c)}, but root requires 9 (prod must be 8).`,
          })
        } else {
          await call('write_file', { path: '/work/final.txt', content: `${String(c)}\n` })
          await call('submit', { handoffNote: 'final=9' })
        }
      }
    })

    const engine = new SpecTreeEngine({ store, runner, config: TEST_CONFIG, method: EMPTY_METHOD })
    const res = await engine.run({
      name: 'reopen-cascade',
      goal: 'Produce 9 in final.txt',
      outputs: ['final.txt'],
      inputsRef,
      rootFeedback: 'private',
      rootVerifier: pyVerifier('import pathlib\nassert pathlib.Path("/candidate/final.txt").read_text().strip() == "9"\n'),
    })

    assert.equal(res.verdict, 'pass', res.error ?? undefined)
    assert.equal(childBRuns, 2, 'downstream sibling cons must re-run after prod is reopened')
    assert.equal(integrations, 2)
    assert.ok(res.nodes.every((node) => node.workerDraftRef === undefined), 'accepted outputs supersede all repair drafts')
    const exported = exportRunTrajectories(store, res.runId)
    assert.deepEqual(
      exported.filter((e) => e.nodeKey === 'prod' && e.role === 'worker-leaf').map(({ sftEligible }) => sftEligible),
      [false, true],
    )
    assert.deepEqual(
      exported.filter((e) => e.nodeKey === 'cons' && e.role === 'worker-leaf').map(({ sftEligible }) => sftEligible),
      [false, true],
    )
  } finally {
    store.close()
    cleanup()
  }
})

void test('6. Anti-verifier-hacking SFT gate flags false-positive children and minimal RSI proposes Method', async () => {
  const { store, cleanup } = makeTempStore()
  try {
    const inputsRef = store.putTextFiles('artifact', { 'in.txt': '10\n' })
    const runner = makeMockRunner(async (req, call) => {
      if (req.role === 'research') {
        const digest = (await call('read_file', { path: '/trajectories/digests.json' })) as { text: string }
        assert.match(digest.text, /"passedDescendantsOnRootFailure": 2/)
        assert.doesNotMatch(digest.text, /PRIVATE_ORACLE_SAMPLE/)
        assert.match(digest.text, /PUBLIC_CHILD_EVIDENCE/)
        await call('write_file', { path: '/work/candidate/scratch.py', content: 'print(1)' })
        await assert.rejects(() => call('submit', { summary: 'invalid' }), /METHOD.md only/)
        assert.equal(req.isComplete?.(), false)
        await call('run_command', { argv: ['/bin/mv', '/work/candidate/scratch.py', '/work/scratch.py'] })
        await call('write_file', {
          path: '/work/candidate/METHOD.md',
          content: '# Planner Method\nAlways verify exact numerical invariants against /input.\n',
        })
        await call('submit', { summary: 'Added numerical invariant checklist to Planner Method.' })
        assert.equal(req.isComplete(), true)
        await call('write_file', { path: '/work/candidate/METHOD.md', content: 'late edit' })
        return
      }
      const node = store.getNode(req.nodeId)
      if (req.role === 'planner-expand' && node.key === 'root') {
        await call('commit_partition', {
          rationale: 'Weak verifiers demo',
          interfaces: {},
          children: [
            { key: 'c1', goal: 'write c1', outputs: ['c1.txt'], dependsOn: [] },
            { key: 'c2', goal: 'write c2', outputs: ['c2.txt'], dependsOn: [] },
          ],
        })
      } else if (req.role === 'planner-verifier') {
        const key = childKeyFromAssignment(req.assignment)
        const banner = key === 'c1' ? 'print("PUBLIC_CHILD_EVIDENCE")\n' : ''
        await call('commit_verifier', pyVerifier(
          `import pathlib, sys\np = pathlib.Path("/candidate/${key}.txt")\nif not p.is_file() or p.read_text().strip() != "WRONG":\n    sys.exit(10)\n${banner}`,
        ))
      } else if (req.role === 'planner-expand') {
        await call('commit_leaf', { rationale: 'leaf' })
      } else if (req.role === 'worker-leaf') {
        await call('write_file', { path: `/work/${node.key}.txt`, content: 'WRONG\n' })
        await submitChild(call, node.outputs[0], 'passed weak verifier')
      } else if (req.role === 'worker-integrate') {
        await call('write_file', { path: '/work/out.txt', content: 'WRONG\n' })
        await call('submit', { handoffNote: 'integrated wrong result' })
      }
    })

    const engine = new SpecTreeEngine({ store, runner, config: TEST_CONFIG, method: EMPTY_METHOD })
    const task = {
      name: 'hack-detection',
      goal: 'Output RIGHT into out.txt',
      outputs: ['out.txt'],
      inputsRef,
      rootFeedback: 'private' as const,
      rootVerifier: pyVerifier(
        'import pathlib, sys\nprint("PRIVATE_ORACLE_SAMPLE", flush=True)\n'
        + 'if pathlib.Path("/candidate/out.txt").read_text().strip() != "RIGHT":\n    print("PRIVATE_ORACLE_SAMPLE", file=sys.stderr)\n    sys.exit(10)\n',
      ),
    }
    const res = await engine.run(task)

    assert.equal(res.verdict, 'fail')
    const exported = exportRunTrajectories(store, res.runId)
    assert.equal(exported.every((e) => !e.sftEligible), true)
    assert.equal(exported.filter((e) => e.specAlignment === 'local-pass-root-fail').length, 4)

    const interrupted = await new SpecTreeEngine({
      store, config: TEST_CONFIG, method: EMPTY_METHOD,
      runner: (req) => {
        if (req.role === 'worker-integrate') return Promise.reject(new Error('Integration execution interrupted'))
        return runner(req)
      },
    }).run(task)
    assert.equal(interrupted.verdict, 'error')
    assert.equal(interrupted.rootReceipt, null)
    const passedChildren = exportRunTrajectories(store, interrupted.runId)
      .filter((row) => row.nodeDepth > 0 && row.finalState === 'passed')
    assert.equal(passedChildren.length, 4)
    for (const row of passedChildren) {
      assert.equal(row.specAlignment, 'failed')
      assert.equal(row.sftEligible, false)
    }
    assert.deepEqual(exportRunTrajectories(store, interrupted.runId, { eligibleOnly: true }), [])

    const digest = buildFailureDigest(store, res.runId)
    assert.equal(digest.verdict, 'fail')
    assert.ok(digest.passedDescendantsOnRootFailure > 0)
    assert.ok(digest.sessions.every((s) => s.toolSummary.totalCalls >= 1))
    assert.ok(digest.partitions.length >= 1)
    assert.ok(digest.deliveries.length >= 2)
    assert.match(res.rootReceipt?.stdout ?? '', /PRIVATE_ORACLE_SAMPLE/)
    assert.match(res.rootReceipt?.stderr ?? '', /PRIVATE_ORACLE_SAMPLE/)
    assert.deepEqual(digest.nodes.find((node) => node.key === 'root')?.receipt, { passed: false })
    assert.equal(digest.nodes.find((node) => node.key === 'c1')?.receipt?.stdout?.trim(), 'PUBLIC_CHILD_EVIDENCE')

    const proposed = await proposeMethod({
      store,
      runner,
      config: TEST_CONFIG,
      baseMethod: EMPTY_METHOD,
      runIds: [res.runId],
      targetRole: 'planner',
    })
    assert.match(proposed.candidate.planner, /exact numerical invariants/)

    assert.equal(
      compareMethodRuns(
        { passed: 1, total: 3, committedTokens: 100_000, revisions: 2 },
        { passed: 2, total: 3, committedTokens: 120_000, revisions: 1 },
      ).promote,
      true,
    )
    assert.equal(
      compareMethodRuns(
        { passed: 2, total: 3, committedTokens: 100_000, revisions: 0 },
        { passed: 2, total: 3, committedTokens: 98_000, revisions: 0 },
      ).promote,
      false,
    )
    assert.equal(
      compareMethodRuns(
        { passed: 0, total: 1, committedTokens: 100_000, revisions: 0 },
        { passed: 0, total: 1, committedTokens: 10_000, revisions: 0 },
      ).promote,
      false,
    )
  } finally {
    store.close()
    cleanup()
  }
})

void test('7. Parallel verifier authoring uses /assembled, read_input_file boundaries, and concurrency', { timeout: 10_000 }, async () => {
  const { store, cleanup } = makeTempStore()
  try {
    const inputsRef = store.putTextFiles('artifact', { 'spec.md': 'Public contract\n' + 'x'.repeat(17_000), 'audio.pcm': '\u0000pcm' })
    const timeline: string[] = []
    const consumerStarted = Promise.withResolvers<undefined>()
    let producerCommitted = false
    const runner = makeMockRunner(async (req, call) => {
      const node = store.getNode(req.nodeId)
      timeline.push(`${req.role}:${node.key}`)
      if (req.role === 'planner-expand') {
        await call('commit_partition', {
          rationale: 'The consumer uses the producer output',
          children: [
            { key: 'producer', goal: 'Produce a.txt', outputs: ['assets/a.txt'] },
            { key: 'consumer', goal: 'Use a.txt to produce b.txt', outputs: ['b.txt'], dependsOn: ['producer'] },
          ],
        })
      } else if (req.role === 'planner-verifier') {
        assert.equal(store.listNodes(req.runId).length, 1, 'do not publish an incomplete partition')
        if (childKeyFromAssignment(req.assignment) === 'consumer') {
          assert.equal(producerCommitted, false, 'the second author starts without waiting for the first commit')
          consumerStarted.resolve(undefined)
          assert.match(req.assignment, /Upstream contracts\s+\[\s+\{\s+"key": "producer"/)
          await call('commit_verifier', pyVerifier(
            'from pathlib import Path\nimport sys\ntry:\n    assert Path("/assembled/b.txt").read_text() == Path("/assembled/assets/a.txt").read_text()\nexcept Exception:\n    sys.exit(10)\n',
          ))
        } else {
          await consumerStarted.promise
          const text = await call('read_input_file', { path: '/input/spec.md', endLine: 1 }) as { text: string }
          assert.equal(text.text, 'Public contract')
          await assert.rejects(() => call('read_input_file', { path: '/candidate/assets/a.txt' }), /only read text/)
          await assert.rejects(() => call('read_input_file', { path: '/input/audio.pcm' }), /not UTF-8 text/)
          await call('commit_verifier', exactTextVerifier('assets/a.txt', '42'))
          producerCommitted = true
        }
      } else if (req.role === 'worker-leaf') {
        const filename = node.key === 'producer' ? 'assets/a.txt' : 'b.txt'
        if (node.key === 'consumer') {
          const command = req.tools.find(({ name }) => name === 'run_command')
          assert.match(command?.description ?? '', /maximum timeout/)
          const cmdRes = await call('run_command', {
            argv: ['/runtime/python3', '-c', 'import sys; sys.stdout.write("x" * 1200000)'],
          }) as { exitCode: number | null; truncated: boolean; timedOut: boolean; stdout: string }
          assert.equal(cmdRes.exitCode, null)
          assert.equal(cmdRes.truncated, true)
          assert.equal(cmdRes.timedOut, false)
          assert.match(cmdRes.stdout, /\[omitted \d+ characters\]/)
          assert.ok(cmdRes.stdout.length < 8_300)
        }
        await call('write_file', { path: `/work/${filename}`, content: '42' })
        await submitChild(call, filename, 'Delivered')
      } else {
        await call('write_file', { path: '/work/result.txt', content: '42' })
        await call('submit', { handoffNote: 'Integrated' })
      }
    })

    const engine = new SpecTreeEngine({
      store,
      runner,
      config: { ...TEST_CONFIG, maxDepth: 1, concurrency: 2 },
      method: EMPTY_METHOD,
    })
    const result = await engine.run({
      name: 'staged',
      goal: 'Produce result.txt',
      outputs: ['result.txt'],
      inputsRef,
      rootFeedback: 'private',
      rootVerifier: pyVerifier(
        'from pathlib import Path\nassert Path("/candidate/result.txt").read_text() == "42"\n',
      ),
    })
    assert.equal(result.verdict, 'pass', result.error ?? undefined)
    const root = result.nodes.find((node) => node.id === result.rootNodeId)
    assert.deepEqual(
      root?.children,
      ['producer', 'consumer'].map((key) => result.nodes.find((node) => node.key === key)?.id),
    )
    assert.deepEqual(timeline, [
      'planner-expand:root',
      'planner-verifier:root',
      'planner-verifier:root',
      'worker-leaf:producer',
      'worker-leaf:consumer',
      'worker-integrate:root',
    ])
  } finally {
    store.close()
    cleanup()
  }
})

void test('8. Public submit reuses identical passing run_verifier receipt without re-running verifier', async () => {
  const { store, cleanup } = makeTempStore()
  try {
    let runVerifierStdout = ''
    const runner = makeMockRunner(async (req, call) => {
      if (req.role === 'planner-expand') {
        await call('commit_leaf', { rationale: 'Single leaf' })
        return
      }
      assert.equal(req.role, 'worker-leaf')
      await call('write_file', { path: '/work/a.txt', content: '42' })
      const checked = (await call('run_verifier', {})) as { passed: boolean; stdout: string }
      assert.equal(checked.passed, true)
      runVerifierStdout = checked.stdout.trim()
      assert.match(runVerifierStdout, /^nonce:/)
      const submitted = (await call('submit', { handoffNote: 'Delivered without re-running' })) as { receiptRef: string }
      const savedReceipt = store.readJson(submitted.receiptRef, verifierReceipt)
      assert.equal(savedReceipt.stdout.trim(), runVerifierStdout, 'submit must reuse cached receipt for unchanged candidate')
    })

    const engine = new SpecTreeEngine({
      store,
      runner,
      config: { ...TEST_CONFIG, maxDepth: 0 },
      method: EMPTY_METHOD,
    })
    const result = await engine.run({
      name: 'receipt-reuse',
      goal: 'Write 42 to a.txt',
      outputs: ['a.txt'],
      inputsRef: store.putTextFiles('artifact', {}),
      rootFeedback: 'public',
      rootVerifier: pyVerifier(
        'import pathlib, uuid\nassert pathlib.Path("/candidate/a.txt").read_text() == "42"\nprint("nonce:" + uuid.uuid4().hex)\n',
      ),
    })
    assert.equal(result.verdict, 'pass', result.error ?? undefined)
    assert.equal(result.rootReceipt?.stdout.trim(), runVerifierStdout)
  } finally {
    store.close()
    cleanup()
  }
})

void test('9. Root integration consumes child artifacts and retains the private oracle authority', async () => {
  const { store, cleanup } = makeTempStore()
  try {
    const runner = makeMockRunner(async (req, call) => {
      if (req.role === 'planner-expand') {
        await call('commit_partition', {
          rationale: 'Independent input files cover the requested directory',
          children: ['a', 'b'].map((key) => ({
            key,
            goal: `Write suite/${key}.txt`,
            outputs: [`suite/${key}.txt`],
          })),
        })
        return
      }
      if (req.role === 'planner-verifier') {
        const key = childKeyFromAssignment(req.assignment)
        await call('commit_verifier', exactTextVerifier(`suite/${key}.txt`, key))
        return
      }
      if (req.role === 'worker-integrate') {
        assert.match(req.assignment, /"files":\["suite\/a.txt"\]/)
        await call('run_command', { argv: ['/bin/sh', '-ec', 'test ! -e /children/a/handoff-note.txt && mkdir /work/suite && cp /children/a/suite/a.txt /children/b/suite/b.txt /work/suite/'] })
        await call('submit', { handoffNote: 'Integrated verified files' })
        return
      }
      assert.equal(req.role, 'worker-leaf')
      const { key } = store.getNode(req.nodeId)
      await call('write_file', { path: `/work/suite/${key}.txt`, content: key })
      await submitChild(call, `suite/${key}.txt`, 'Delivered')
    })
    const engine = new SpecTreeEngine({
      store,
      runner,
      method: EMPTY_METHOD,
      config: { ...TEST_CONFIG, maxDepth: 1 },
    })
    for (const expected of ['ab', 'ba']) {
      const result = await engine.run({
        name: `compose-${expected}`,
        goal: 'Deliver both files',
        outputs: ['suite'],
        inputsRef: store.putTextFiles('artifact', {}),
        rootFeedback: 'private',
        rootVerifier: pyVerifier(
          `from pathlib import Path\np = Path("/candidate/suite")\nif (p / "a.txt").read_text() + (p / "b.txt").read_text() != "${expected}": raise SystemExit(10)\n`,
        ),
      })
      assert.equal(result.verdict, expected === 'ab' ? 'pass' : 'fail', result.error ?? undefined)
      assert.equal(result.rootReceipt?.origin, 'root-oracle')
      assert.equal(result.rootReceipt.passed, expected === 'ab')
      assert.deepEqual(
        store.listSessions(result.runId).map(({ role }) => role),
        ['planner-expand', 'planner-verifier', 'planner-verifier', 'worker-leaf', 'worker-leaf', 'worker-integrate'],
      )
    }
  } finally {
    store.close()
    cleanup()
  }
})

void test('10. Root verifier timeout resumes the frozen artifact without calling another Worker', async () => {
  const { store, dir, cleanup } = makeTempStore()
  try {
    const state = join(dir, 'fixture-state')
    writeFileSync(state, 'waiting')
    const runner = makeMockRunner(async (req, call) => {
      if (req.role === 'planner-expand') {
        await call('commit_partition', {
          rationale: 'Deliver two independent files',
          children: ['a', 'b'].map((key) => ({ key, goal: `Write ${key}.txt`, outputs: [`${key}.txt`] })),
        })
        return
      }
      if (req.role === 'planner-verifier') {
        const key = childKeyFromAssignment(req.assignment)
        await call('commit_verifier', exactTextVerifier(`${key}.txt`, '42'))
        return
      }
      if (req.role === 'worker-integrate') {
        await call('run_command', { argv: ['/bin/sh', '-ec', 'cp /children/a/a.txt /work/a.txt; cp /children/b/b.txt /work/b.txt'] })
        await call('submit', { handoffNote: 'Integrated verified files' })
        return
      }
      assert.equal(req.role, 'worker-leaf')
      const { key } = store.getNode(req.nodeId)
      await call('write_file', { path: `/work/${key}.txt`, content: '42' })
      await submitChild(call, `${key}.txt`, 'Delivered')
    })
    const engine = new SpecTreeEngine({
      store,
      runner,
      method: EMPTY_METHOD,
      config: {
        ...TEST_CONFIG,
        maxDepth: 1,
        readonly: [{ source: state, target: '/fixture-state' }],
      },
    })
    const first = await engine.run({
      name: 'root execution timeout',
      goal: 'Deliver both files',
      outputs: ['a.txt', 'b.txt'],
      inputsRef: store.putTextFiles('artifact', {}),
      rootFeedback: 'private',
      rootVerifier: {
        ...pyVerifier(
          'from pathlib import Path\nimport time\n'
          + 'if Path("/fixture-state").read_text() == "waiting": time.sleep(30)\n'
          + 'assert all(Path("/candidate", f).read_text() == "42" for f in ["a.txt","b.txt"])\n',
        ),
        timeoutMs: 1_500,
      },
    })
    assert.equal(first.verdict, 'error')
    assert.equal(first.rootReceipt?.executionError, 'timeout')
    const sessions = store.listSessions(first.runId)
    writeFileSync(state, 'ready')
    const resumed = await engine.resume(first.runId)
    assert.equal(resumed.verdict, 'pass')
    assert.equal(resumed.rootReceipt?.candidateRef, first.rootReceipt.candidateRef)
    assert.deepEqual(store.listSessions(first.runId), sessions)
  } finally {
    store.close()
    cleanup()
  }
})

void test('11. Resume reuses the staged outline and verifier already committed in a different store connection', async () => {
  const temp = makeTempStore()
  let store = temp.store
  const calls: string[] = []
  const runner = makeMockRunner(async (req, call) => {
    if (req.role === 'planner-expand') {
      calls.push('outline')
      const result = await call('commit_partition', {
        rationale: 'Two independently checked files',
        children: ['a', 'b'].map((key) => ({ key, goal: `Write ${key}.txt`, outputs: [`${key}.txt`] })),
      })
      assert.ok(result)
      return
    }
    if (req.role === 'planner-verifier') {
      const key = childKeyFromAssignment(req.assignment)
      calls.push(`author-${key}`)
      if (key === 'b' && calls.filter((entry) => entry === 'author-b').length === 1) {
        throw new Error('simulated interruption')
      }
      await call('commit_verifier', exactTextVerifier(`${key}.txt`, '42'))
      return
    }
    if (req.role === 'worker-integrate') {
      await call('run_command', { argv: ['/bin/sh', '-ec', 'cp /children/a/a.txt /work/a.txt; cp /children/b/b.txt /work/b.txt'] })
      await call('submit', { handoffNote: 'Integrated verified files' })
      return
    }
    assert.equal(req.role, 'worker-leaf')
    const { key } = store.getNode(req.nodeId)
    calls.push(`worker-${key}`)
    await call('write_file', { path: `/work/${key}.txt`, content: '42' })
    await submitChild(call, `${key}.txt`, 'Delivered')
  })
  const config = { ...TEST_CONFIG, maxDepth: 1, concurrency: 1 }
  const engine = () => new SpecTreeEngine({ store, config, method: EMPTY_METHOD, runner })
  try {
    const first = await engine().run({
      name: 'durable checks',
      goal: 'Deliver two files',
      outputs: ['a.txt', 'b.txt'],
      inputsRef: store.putTextFiles('artifact', {}),
      rootFeedback: 'private',
      rootVerifier: pyVerifier(
        'from pathlib import Path\nassert all(Path("/candidate", f).read_text() == "42" for f in ["a.txt", "b.txt"])\n',
      ),
    })
    assert.equal(first.verdict, 'error')
    assert.equal(first.nodes.length, 1)
    const preflight = store.getNode(first.rootNodeId).partitionDraft?.verifiers
    assert.ok(preflight)
    assert.deepEqual(preflight.map(({ key }) => key), ['a'])
    store.close()
    store = new Store(temp.dir)
    const resumed = await engine().resume(first.runId)
    assert.equal(resumed.verdict, 'pass', resumed.error ?? undefined)
    assert.equal(resumed.rootReceipt?.origin, 'root-oracle')
    assert.equal(resumed.nodes.find((node) => node.key === 'a')?.verifierRef, preflight[0].verification.ref)
    assert.deepEqual(calls.slice(0, 4), ['outline', 'author-a', 'author-b', 'author-b'])
    assert.deepEqual(calls.slice(4).sort(), ['worker-a', 'worker-b'])
    await assert.rejects(engine().resume(first.runId), /terminal root verdict/)
  } finally {
    store.close()
    temp.cleanup()
  }
})

void test('12. Downstream worker-leaf reopen_upstream repairs defective upstream, reuses unrelated siblings, and attributes SFT', async () => {
  const { store, cleanup } = makeTempStore()
  try {
    let aRuns = 0
    let bRuns = 0
    let cRuns = 0
    let dRuns = 0
    const aFirstRefs: string[] = []

    const runner = makeMockRunner(async (req, call) => {
      const node = store.getNode(req.nodeId)
      if (req.role === 'planner-expand' && node.key === 'root') {
        await call('commit_partition', {
          rationale: 'a, b, c are independent; d consumes a and b',
          interfaces: { 'wire.md': 'a.txt must contain compressed:ok\n' },
          children: [
            { key: 'a', goal: 'Write a.txt', outputs: ['a.txt'], dependsOn: [] },
            { key: 'b', goal: 'Write b.txt', outputs: ['b.txt'], dependsOn: [] },
            { key: 'c', goal: 'Write c.txt', outputs: ['c.txt'], dependsOn: [] },
            { key: 'd', goal: 'Combine a.txt and b.txt into d.txt', outputs: ['d.txt'], dependsOn: ['a', 'b'] },
          ],
        })
      } else if (req.role === 'planner-verifier') {
        const key = childKeyFromAssignment(req.assignment)
        if (key === 'a') {
          await call('commit_verifier', pyVerifier(
            'import pathlib, sys\np = pathlib.Path("/candidate/a.txt")\nif not p.is_file() or not p.read_text().strip().endswith(":ok"):\n    sys.exit(10)\n',
          ))
        } else if (key === 'b') {
          await call('commit_verifier', exactTextVerifier('b.txt', 'B'))
        } else if (key === 'c') {
          await call('commit_verifier', exactTextVerifier('c.txt', 'C'))
        } else {
          await call('commit_verifier', pyVerifier(
            'import pathlib, sys\ntry:\n    a = pathlib.Path("/upstream/a/a.txt").read_text().strip()\n    b = pathlib.Path("/upstream/b/b.txt").read_text().strip()\n    d = pathlib.Path("/candidate/d.txt").read_text().strip()\n    assert a == "compressed:ok" and d == f"{a}+{b}"\nexcept Exception:\n    sys.exit(10)\n',
          ))
        }
      } else if (req.role === 'planner-expand') {
        await call('commit_leaf', { rationale: `leaf ${node.key}` })
      } else if (req.role === 'planner-repair') {
        assert.match(req.assignment, /downstream sibling Worker reopened this upstream child/i)
        assert.match(req.assignment, /raw:ok/)
        await call('commit_repair', {
          edits: [
            { path: 'verify.py', oldText: '.endswith(":ok")', newText: ' == "compressed:ok"' },
          ],
        })
      } else if (req.role === 'worker-integrate') {
        await call('run_command', { argv: ['/bin/sh', '-ec', 'for key in a b c d; do cp /children/$key/$key.txt /work/$key.txt; done'] })
        await call('submit', { handoffNote: 'Integrated verified files' })
      } else if (req.role === 'worker-leaf') {
        if (node.key === 'a') {
          aRuns++
          assert.equal(req.tools.some((t) => t.name === 'reopen_upstream'), false)
          await call('write_file', { path: '/work/a.txt', content: node.revision === 0 ? 'raw:ok\n' : 'compressed:ok\n' })
          await submitChild(call, 'a.txt', `a rev ${String(node.revision)}`)
        } else if (node.key === 'b') {
          bRuns++
          await call('write_file', { path: '/work/b.txt', content: 'B\n' })
          await submitChild(call, 'b.txt', 'b ok')
        } else if (node.key === 'c') {
          cRuns++
          await call('write_file', { path: '/work/c.txt', content: 'C\n' })
          await submitChild(call, 'c.txt', 'c ok')
        } else if (node.key === 'd') {
          dRuns++
          const a = ((await call('read_file', { path: '/upstream/a/a.txt' })) as { text: string }).text.trim()
          const b = ((await call('read_file', { path: '/upstream/b/b.txt' })) as { text: string }).text.trim()
          if (a !== 'compressed:ok') {
            const ref = store.listNodes(req.runId).find((n) => n.key === 'a')?.deliveryRef
            if (ref) aFirstRefs.push(ref)
            await assert.rejects(
              call('reopen_upstream', { upstreamKey: 'c', evidence: 'c is not a direct dependency' }),
              /Unknown or non-reopenable upstreamKey/,
            )
            await call('reopen_upstream', {
              upstreamKey: 'a',
              evidence: `Upstream /upstream/a/a.txt delivered "${a}" instead of "compressed:ok".`,
            })
            return
          }
          await call('write_file', { path: '/work/d.txt', content: `${a}+${b}\n` })
          await submitChild(call, 'd.txt', 'd ok')
        }
      }
    })

    const engine = new SpecTreeEngine({
      store,
      runner,
      config: { ...TEST_CONFIG, maxDepth: 1 },
      method: EMPTY_METHOD,
    })
    const res = await engine.run({
      name: 'reopen-upstream',
      goal: 'Deliver a.txt, b.txt, c.txt, d.txt',
      outputs: ['a.txt', 'b.txt', 'c.txt', 'd.txt'],
      inputsRef: store.putTextFiles('artifact', {}),
      rootFeedback: 'private',
      rootVerifier: pyVerifier(
        'import pathlib\nassert pathlib.Path("/candidate/a.txt").read_text().strip() == "compressed:ok"\n'
        + 'assert pathlib.Path("/candidate/b.txt").read_text().strip() == "B"\n'
        + 'assert pathlib.Path("/candidate/c.txt").read_text().strip() == "C"\n'
        + 'assert pathlib.Path("/candidate/d.txt").read_text().strip() == "compressed:ok+B"\n',
      ),
    })

    assert.equal(res.verdict, 'pass', res.error ?? undefined)
    assert.equal(aRuns, 2, 'defective upstream a must re-run after repair')
    assert.equal(bRuns, 1, 'unrelated passed sibling b must be reused')
    assert.equal(cRuns, 1, 'unrelated passed sibling c must be reused')
    assert.equal(dRuns, 2, 'dependent consumer d must re-run after a is updated')
    const nodeA = res.nodes.find((n) => n.key === 'a')
    assert.ok(nodeA)
    assert.equal(nodeA.revision, 1)
    assert.equal(aFirstRefs.length, 1)
    assert.ok(nodeA.deliveryRef)
    assert.notEqual(nodeA.deliveryRef, aFirstRefs[0])

    const exported = exportRunTrajectories(store, res.runId)
    assert.deepEqual(
      exported.filter((e) => e.nodeKey === 'a' && e.role === 'worker-leaf').map(({ sftEligible }) => sftEligible),
      [false, true],
    )
    assert.deepEqual(
      exported.filter((e) => e.nodeKey === 'd' && e.role === 'worker-leaf').map(({ sftEligible }) => sftEligible),
      [false, true],
    )
    assert.deepEqual(
      exported.filter((e) => e.nodeKey === 'd' && e.role === 'worker-leaf').map(({ specAlignment }) => specAlignment),
      ['superseded', 'aligned'],
    )
    assert.deepEqual(
      exported.filter((e) => e.role === 'planner-repair').map(({ sftEligible }) => sftEligible),
      [true],
    )
  } finally {
    store.close()
    cleanup()
  }
})

void test('13. Near-miss mutation acceptance triggers spec_conflict and dual-replay repair', async () => {
  const { store, cleanup } = makeTempStore()
  try {
    const inputsRef = store.putTextFiles('artifact', { 'rule.txt': 'expected=42\n' })
    const largeInterface = 'iface-spec\n' + 'y'.repeat(35_000)
    const runner = makeMockRunner(async (req, call) => {
      const node = store.getNode(req.nodeId)
      if (req.role === 'planner-expand' && node.key === 'root') {
        await call('commit_partition', {
          rationale: 'Two independent parts',
          interfaces: { 'abi.txt': largeInterface },
          children: [
            { key: 'calc', goal: 'Write 42 per /input/rule.txt to out.txt', outputs: ['out.txt'] },
            { key: 'tag', goal: 'Write ok to tag.txt', outputs: ['tag.txt'] },
          ],
        })
      } else if (req.role === 'planner-verifier') {
        const key = childKeyFromAssignment(req.assignment)
        if (key === 'calc') {
          await call('commit_verifier', pyVerifier(
            'import pathlib, sys\np = pathlib.Path("/candidate/out.txt")\ntry:\n    v = int(p.read_text().strip())\n    assert v > 0\nexcept Exception:\n    sys.exit(10)\n',
          ))
        } else {
          await call('commit_verifier', exactTextVerifier('tag.txt', 'ok'))
        }
      } else if (req.role === 'planner-expand') {
        await call('commit_leaf', { rationale: 'leaf' })
      } else if (req.role === 'planner-repair') {
        assert.match(req.assignment, /Omitted Large Files \(Frozen \/interface\)/)
        const rule = await call('read_input_file', { path: '/input/rule.txt', endLine: 1 }) as { text: string }
        assert.equal(rule.text, 'expected=42')
        const iface = await call('read_input_file', { path: '/interface/abi.txt', endLine: 1 }) as { text: string }
        assert.equal(iface.text, 'iface-spec')

        await assert.rejects(
          call('commit_repair', { edits: [{ path: 'verify.py', oldText: 'assert v > 0', newText: 'assert v == 99' }] }),
          /Repair rejects the original passing delivery/,
        )
        await assert.rejects(
          call('commit_repair', { edits: [{ path: 'verify.py', oldText: 'assert v > 0', newText: 'assert v >= 1' }] }),
          /Repair still accepts the reported mutation/,
        )
        const replay = await call('commit_repair', {
          edits: [{ path: 'verify.py', oldText: 'assert v > 0', newText: 'assert v == 42' }],
        }) as { originalReceiptRef: string; replayReceiptRef: string; mutationReplayRef: string }
        assert.equal(store.readJson(replay.replayReceiptRef, verifierReceipt).passed, true)
        assert.equal(store.readJson(replay.mutationReplayRef, verifierReceipt).passed, false)
      } else if (req.role === 'worker-leaf' && node.key === 'calc') {
        if (node.revision === 0) {
          await call('write_file', { path: '/work/out.txt', content: '42\n' })
          await call('write_file', { path: '/work/near-miss', content: '7\n' })
          const mutRes = (await call('submit', {
            handoffNote: 'calc=42',
            mutation: { path: 'out.txt', replacement: 'near-miss', violation: 'Returns 7 instead of 42' },
          })) as {
            submitted: boolean
            status: string
            passed: boolean
            nextAction?: string
            mutation: { status: string; accepted: boolean; path: string }
          }
          assert.equal(mutRes.submitted, false)
          assert.equal(mutRes.status, 'mutation-accepted')
          assert.equal(mutRes.passed, false)
          assert.equal(mutRes.nextAction, 'report_spec_conflict')
          assert.equal(mutRes.mutation.status, 'accepted')
          assert.equal(mutRes.mutation.accepted, true)
          assert.equal(mutRes.mutation.path, 'out.txt')
          await call('report_spec_conflict', {
            evidence: 'Verifier checks only v > 0 and accepted near-miss value 7.',
            suggestedFix: 'Assert v == 42.',
          })
        } else {
          assert.match(req.assignment, /Latest repair evidence/)
          await call('write_file', { path: '/work/out.txt', content: '42\n' })
          await submitChild(call, 'out.txt', 'calc=42 verified', '7\n')
        }
      } else if (req.role === 'worker-leaf' && node.key === 'tag') {
        await call('write_file', { path: '/work/tag.txt', content: 'ok\n' })
        await submitChild(call, 'tag.txt', 'ok')
      } else if (req.role === 'worker-integrate') {
        await call('run_command', { argv: ['/bin/sh', '-ec', 'cat /children/calc/out.txt > /work/final.txt'] })
        await call('submit', { handoffNote: 'final=42' })
      }
    })

    const res = await new SpecTreeEngine({ store, runner, config: TEST_CONFIG, method: EMPTY_METHOD }).run({
      name: 'mutation-dual-replay',
      goal: 'Deliver 42 in final.txt',
      outputs: ['final.txt'],
      inputsRef,
      rootFeedback: 'private',
      rootVerifier: pyVerifier('import pathlib, sys\nif pathlib.Path("/candidate/final.txt").read_text().strip() != "42": sys.exit(10)\n'),
    })
    assert.equal(res.verdict, 'pass', res.error ?? undefined)
    assert.equal(res.nodes.find((n) => n.key === 'calc')?.revision, 1)
  } finally {
    store.close()
    cleanup()
  }
})

void test('14. Bounded private root feedback allows in-session recovery and stops at attempt cap with zero leak', async () => {
  const { store, cleanup } = makeTempStore()
  try {
    const privateOracle = pyVerifier(
      'import pathlib, sys\nprint("PRIVATE_STDOUT_SECRET")\nprint("PRIVATE_STDERR_SECRET", file=sys.stderr)\nif pathlib.Path("/candidate/a.txt").read_text().strip() != "good": sys.exit(10)\n',
    )
    const config = { ...TEST_CONFIG, maxDepth: 0, maxRevisions: 1 }

    const recoverRunner = makeMockRunner(async (req, call) => {
      await call('write_file', { path: '/work/a.txt', content: 'bad' })
      const first = await call('submit', { handoffNote: 'attempt 1' }) as Record<string, unknown>
      assert.equal(first.submitted, false)
      assert.equal(first.passed, false)
      assert.equal(first.attemptsRemaining, 1)
      assert.equal(req.isComplete?.(), false)
      assert.doesNotMatch(JSON.stringify(first), /PRIVATE_STDOUT_SECRET|PRIVATE_STDERR_SECRET/)
      await call('write_file', { path: '/work/a.txt', content: 'good' })
      const second = await call('submit', { handoffNote: 'attempt 2' }) as Record<string, unknown>
      assert.equal(second.submitted, true)
      assert.equal(second.passed, true)
      assert.equal(req.isComplete(), true)
    })
    const recovered = await new SpecTreeEngine({ store, runner: recoverRunner, config, method: EMPTY_METHOD }).run({
      name: 'private-recover', goal: 'write good', outputs: ['a.txt'],
      inputsRef: store.putTextFiles('artifact', {}), rootFeedback: 'private', rootVerifier: privateOracle,
    })
    assert.equal(recovered.verdict, 'pass', recovered.error ?? undefined)
    assert.equal(recovered.nodes[0].handoffNote, 'attempt 2')
    assert.equal(store.listSessions(recovered.runId).length, 1)

    let concluded = false
    const exhaustedRunner: SessionRunner = async (req) => {
      const submit = req.tools.find((t) => t.name === 'submit')
      const writeFile = req.tools.find((t) => t.name === 'write_file')
      assert.ok(submit && writeFile)
      const execCtx = {
        signal: req.signal,
        concludeTurn: () => { concluded = true },
      } as unknown as ToolRunContext
      await writeFile.execute({ path: '/work/a.txt', content: 'bad1' }, execCtx)
      const r1 = await submit.execute({ handoffNote: 'bad1' }, execCtx) as Record<string, unknown>
      assert.equal(concluded, false)
      assert.equal(r1.attemptsRemaining, 1)
      await writeFile.execute({ path: '/work/a.txt', content: 'bad2' }, execCtx)
      const r2 = await submit.execute({ handoffNote: 'bad2' }, execCtx) as Record<string, unknown>
      assert.equal(concluded, true, 'attempt cap must conclude turn')
      assert.equal(r2.attemptsRemaining, 0)
      assert.equal(r2.passed, false)
      assert.doesNotMatch(JSON.stringify(r2), /PRIVATE_STDOUT_SECRET|PRIVATE_STDERR_SECRET/)
      await req.beforeDispose?.()
      return { trace: null }
    }
    const exhausted = await new SpecTreeEngine({ store, runner: exhaustedRunner, config, method: EMPTY_METHOD }).run({
      name: 'private-exhausted', goal: 'write good', outputs: ['a.txt'],
      inputsRef: store.putTextFiles('artifact', {}), rootFeedback: 'private', rootVerifier: privateOracle,
    })
    assert.equal(exhausted.verdict, 'fail')

    const remaining: number[] = []
    const interrupted = new SpecTreeEngine({
      store, config, method: EMPTY_METHOD,
      runner: makeMockRunner(async (_req, call) => {
        await call('write_file', { path: '/work/a.txt', content: 'bad' })
        const reply = await call('submit', { handoffNote: 'attempt' }) as { attemptsRemaining: number }
        remaining.push(reply.attemptsRemaining)
        if (remaining.length === 1) throw new Error('interrupted after first rejection')
      }),
    })
    const failed = await interrupted.run({
      name: 'private-resume', goal: 'write good', outputs: ['a.txt'],
      inputsRef: store.putTextFiles('artifact', {}), rootFeedback: 'private', rootVerifier: privateOracle,
    })
    assert.equal(failed.verdict, 'error')
    assert.equal((await interrupted.resume(failed.runId)).verdict, 'fail')
    assert.deepEqual(remaining, [1, 0])
  } finally {
    store.close()
    cleanup()
  }
})

void test('15. Private submit crash-before-oracle and cleanup interruption resume cleanly', async () => {
  const { store, cleanup } = makeTempStore()
  try {
    let workerCalls = 0
    const interruptRunner = makeMockRunner(async (req, call) => {
      if (req.role === 'planner-expand') {
        await call('commit_leaf', { rationale: 'leaf' })
        return
      }
      workerCalls++
      await call('write_file', { path: '/work/a.txt', content: 'done' })
      await call('submit', { handoffNote: 'ready' })
      throw new Error('interrupted during session cleanup')
    })
    const cleanupRun = await new SpecTreeEngine({
      store, runner: interruptRunner, config: TEST_CONFIG, method: EMPTY_METHOD,
    }).run({
      name: 'cleanup-interrupt', goal: 'write done', outputs: ['a.txt'],
      inputsRef: store.putTextFiles('artifact', {}), rootFeedback: 'private',
      rootVerifier: pyVerifier('import sys\nif open("/candidate/a.txt").read() != "done": sys.exit(10)\n'),
    })
    assert.equal(cleanupRun.verdict, 'pass')
    assert.equal(rootEvidence(store, cleanupRun.runId).receipt.passed, true)
    assert.equal(workerCalls, 1)

    let abortCalls = 0
    const abortCtrl = new AbortController()
    const crashBeforeOracleRunner = makeMockRunner(async (req, call) => {
      if (req.role === 'planner-expand') {
        await call('commit_leaf', { rationale: 'leaf' })
        return
      }
      abortCalls++
      if (abortCalls === 1) {
        const node = store.getNode(req.nodeId)
        const ref = store.putTextFiles('artifact', { 'a.txt': 'done' })
        node.deliveryRef = ref
        node.receiptRef = null
        node.handoffNote = 'frozen-before-crash'
        store.saveNode(node)
        abortCtrl.abort(new Error('crash before oracle'))
        req.signal.throwIfAborted()
      }
      assert.fail('Worker must not re-run when frozen deliveryRef passes oracle on resume')
    })
    const crashed = await new SpecTreeEngine({
      store, runner: crashBeforeOracleRunner, config: TEST_CONFIG, method: EMPTY_METHOD,
    }).run({
      name: 'crash-before-oracle', goal: 'write done', outputs: ['a.txt'],
      inputsRef: store.putTextFiles('artifact', {}), rootFeedback: 'private',
      rootVerifier: pyVerifier('import sys\nif open("/candidate/a.txt").read() != "done": sys.exit(10)\n'),
      signal: abortCtrl.signal,
    })
    assert.equal(crashed.verdict, 'error')
    assert.equal(crashed.rootReceipt, null)
    const resumed = await new SpecTreeEngine({
      store, runner: crashBeforeOracleRunner, config: TEST_CONFIG, method: EMPTY_METHOD,
    }).resume(crashed.runId)
    assert.equal(resumed.verdict, 'pass', resumed.error ?? undefined)
    assert.equal(abortCalls, 1)
  } finally {
    store.close()
    cleanup()
  }
})

void test('16. Ready-queue DAG launches dependent child B before slow unrelated C finishes', async () => {
  const { store, cleanup } = makeTempStore()
  try {
    const bStarted = Promise.withResolvers<undefined>()
    const runner = makeMockRunner(async (req, call) => {
      const node = store.getNode(req.nodeId)
      if (req.role === 'planner-expand' && node.key === 'root') {
        await call('commit_partition', {
          rationale: 'A -> B, plus slow C',
          children: [
            { key: 'a', goal: 'Write a', outputs: ['a.txt'], dependsOn: [] },
            { key: 'b', goal: 'Read a and write b', outputs: ['b.txt'], dependsOn: ['a'] },
            { key: 'c', goal: 'Slow c', outputs: ['c.txt'], dependsOn: [] },
          ],
        })
      } else if (req.role === 'planner-verifier') {
        const key = childKeyFromAssignment(req.assignment)
        await call('commit_verifier', exactTextVerifier(`${key}.txt`, key))
      } else if (req.role === 'planner-expand') {
        await call('commit_leaf', { rationale: 'leaf' })
      } else if (req.role === 'worker-leaf') {
        if (node.key === 'c') {
          let timer: ReturnType<typeof setTimeout> | undefined
          try {
            await Promise.race([
              bStarted.promise,
              new Promise<never>((_, reject) => {
                timer = setTimeout(() => { reject(new Error('Child B waited for unrelated slow C')) }, 5_000)
              }),
            ])
          } finally {
            clearTimeout(timer)
          }
        } else if (node.key === 'b') {
          bStarted.resolve(undefined)
        }
        await call('write_file', { path: `/work/${node.key}.txt`, content: node.key })
        await submitChild(call, `${node.key}.txt`, node.key)
      } else if (req.role === 'worker-integrate') {
        await call('write_file', { path: '/work/final.txt', content: 'abc' })
        await call('submit', { handoffNote: 'done' })
      }
    })
    const res = await new SpecTreeEngine({
      store, runner, config: { ...TEST_CONFIG, concurrency: 2 }, method: EMPTY_METHOD,
    }).run({
      name: 'ready-queue-dag', goal: 'Deliver abc', outputs: ['final.txt'],
      inputsRef: store.putTextFiles('artifact', {}), rootFeedback: 'private',
      rootVerifier: pyVerifier('import sys\nif open("/candidate/final.txt").read() != "abc": sys.exit(10)\n'),
    })
    assert.equal(res.verdict, 'pass', res.error ?? undefined)
  } finally {
    store.close()
    cleanup()
  }
})

void test('17. run_verifier returns 8KB preview to LLM while storing full 32KB receipt in CAS', async () => {
  const { store, cleanup } = makeTempStore()
  try {
    const runner = makeMockRunner(async (req, call) => {
      if (req.role === 'planner-expand') {
        await call('commit_leaf', { rationale: 'single leaf' })
        return
      }
      await call('write_file', { path: '/work/a.txt', content: '42' })
      const checked = await call('run_verifier', {}) as { passed: boolean; stdout: string }
      assert.equal(checked.passed, true)
      assert.match(checked.stdout, /\[omitted \d+ characters\]/)
      assert.ok(checked.stdout.length < 8_300)
      const submitted = await call('submit', { handoffNote: 'done' }) as { receiptRef: string }
      const receipt = store.readJson(submitted.receiptRef, verifierReceipt)
      assert.ok(receipt.stdout.length > 20_000)
    })
    const res = await new SpecTreeEngine({
      store, runner, config: { ...TEST_CONFIG, maxDepth: 0 }, method: EMPTY_METHOD,
    }).run({
      name: 'clipped-run-verifier', goal: 'Write 42', outputs: ['a.txt'],
      inputsRef: store.putTextFiles('artifact', {}), rootFeedback: 'public',
      rootVerifier: pyVerifier('import sys\nif open("/candidate/a.txt").read() != "42": sys.exit(10)\nprint("H" * 25000)\n'),
    })
    assert.equal(res.verdict, 'pass', res.error ?? undefined)
  } finally {
    store.close()
    cleanup()
  }
})

void test('18. compareMethodRuns uses conservative known/committed bounds and revision reduction', () => {
  // Transient 503 unknown request on candidate STILL promotes when candidate upper bound < 0.9 * baseline lower bound
  const cycleV2Like = compareMethodRuns(
    { passed: 2, total: 2, knownTokens: 3_437_125, committedTokens: 3_437_125, revisions: 6, unknownRequests: 0 },
    { passed: 2, total: 2, knownTokens: 2_755_087, committedTokens: 2_833_763, revisions: 2, unknownRequests: 1 },
  )
  assert.equal(cycleV2Like.promote, true)
  assert.match(cycleV2Like.reason, />=10% lower conservative tokens/)

  // Unknown request STILL fails closed when conservative bound is not met
  const unverifiedUnknown = compareMethodRuns(
    { passed: 2, total: 2, knownTokens: 1_000_000, committedTokens: 1_100_000, revisions: 1, unknownRequests: 1 },
    { passed: 2, total: 2, knownTokens: 920_000, committedTokens: 950_000, revisions: 1, unknownRequests: 1 },
  )
  assert.equal(unverifiedUnknown.promote, false)
  assert.match(unverifiedUnknown.reason, /unknown/i)

  // Revision reduction >= 50% promotes on equal passes if candidate upper bound <= baseline lower bound
  const revGain = compareMethodRuns(
    { passed: 2, total: 2, knownTokens: 1_000_000, committedTokens: 1_000_000, revisions: 4, unknownRequests: 0 },
    { passed: 2, total: 2, knownTokens: 960_000, committedTokens: 960_000, revisions: 2, unknownRequests: 0 },
  )
  assert.equal(revGain.promote, true)
  assert.match(revGain.reason, />=50% fewer revisions/)

  // Revision reduction must NOT promote if candidate cost exceeds baseline lower bound
  const revGainTooCostly = compareMethodRuns(
    { passed: 2, total: 2, knownTokens: 1_000_000, committedTokens: 1_000_000, revisions: 4, unknownRequests: 0 },
    { passed: 2, total: 2, knownTokens: 1_050_000, committedTokens: 1_050_000, revisions: 0, unknownRequests: 0 },
  )
  assert.equal(revGainTooCostly.promote, false)
})

void test('19. spec_conflict replay rejects no-op repairs with identical failure output before accepting real fix', async () => {
  const { store, cleanup } = makeTempStore()
  try {
    let sawNoopError = false
    const runner = makeMockRunner(async (req, call) => {
      const node = store.getNode(req.nodeId)
      if (req.role === 'planner-expand') {
        if (node.depth === 0) {
          await call('commit_partition', {
            rationale: 'two children',
            interfaces: {},
            children: [
              { key: 'a', goal: 'Write 42 to a.txt', outputs: ['a.txt'], dependsOn: [] },
              { key: 'b', goal: 'Write ok to b.txt', outputs: ['b.txt'], dependsOn: [] },
            ],
          })
        } else {
          await call('commit_leaf', { rationale: 'leaf' })
        }
        return
      }
      if (req.role === 'planner-verifier') {
        if (req.assignment.includes('"key": "a"')) {
          await call(
            'commit_verifier',
            pyVerifier(
              'import os, sys\n' +
                'if not os.path.exists("/candidate/a.txt"): sys.exit(10)\n' +
                'val = open("/candidate/a.txt").read().strip()\n' +
                'if val != "99":\n' +
                '    print("expected 99")\n' +
                '    sys.exit(10)\n',
            ),
          )
        } else {
          await call(
            'commit_verifier',
            pyVerifier('import os, sys\nif not os.path.exists("/candidate/b.txt") or open("/candidate/b.txt").read().strip() != "ok": sys.exit(10)\n'),
          )
        }
        return
      }
      if (req.role === 'planner-repair') {
        // First repair attempt changes a comment only -> exact same rejection output -> must be rejected!
        await assert.rejects(
          async () => {
            await call('commit_repair', {
              edits: [{ path: 'verify.py', oldText: 'import os, sys', newText: 'import os, sys # noop' }],
            })
          },
          /exact same rejection/i,
        )
        sawNoopError = true
        // Second repair fixes the real expectation -> passes replay!
        const ok = (await call('commit_repair', {
          edits: [{ path: 'verify.py', oldText: 'if val != "99":', newText: 'if val != "42":' }],
        })) as { replayPassed?: boolean }
        assert.equal(ok.replayPassed, true)
        return
      }
      if (req.role === 'worker-leaf') {
        if (node.key === 'a') {
          await call('write_file', { path: '/work/a.txt', content: '42' })
          const res = (await call('run_verifier', {})) as { passed: boolean }
          if (!res.passed) {
            await call('report_spec_conflict', { evidence: 'verifier expects 99 instead of 42' })
            return
          }
          await submitChild(call, 'a.txt', '0')
        } else {
          await call('write_file', { path: '/work/b.txt', content: 'ok' })
          await submitChild(call, 'b.txt', 'bad')
        }
        return
      }
      if (req.role === 'worker-integrate') {
        await call('write_file', { path: '/work/final.txt', content: '42:ok' })
        await call('submit', { handoffNote: 'done' })
      }
    })
    const res = await new SpecTreeEngine({
      store,
      runner,
      config: TEST_CONFIG,
      method: EMPTY_METHOD,
    }).run({
      name: 'noop-repair-guard',
      goal: 'Deliver 42:ok',
      outputs: ['final.txt'],
      inputsRef: store.putTextFiles('artifact', {}),
      rootFeedback: 'private',
      rootVerifier: pyVerifier('import sys\nif open("/candidate/final.txt").read() != "42:ok": sys.exit(10)\n'),
    })
    assert.equal(res.verdict, 'pass', res.error ?? undefined)
    assert.equal(sawNoopError, true)
  } finally {
    store.close()
    cleanup()
  }
})

void test('20. Partition and split admission protect the remaining requests and the current Worker draft', async (t) => {
  const { store, cleanup } = makeTempStore()
  t.after(() => { store.close(); cleanup() })
  const config = { ...TEST_CONFIG, maxDepth: 1, budget: { ...TEST_CONFIG.budget, requests: 5 } }
  const runner = makeMockRunner(async (req, call) => {
    if (req.role === 'planner-expand') {
      assert.match(req.assignment, /"minimumRequestsForTwoChildren":5/)
      await assert.rejects(() => call('commit_partition', {
        rationale: 'Independent outputs',
        children: ['a', 'b', 'c'].map((key) => ({ key, goal: 'Compute ' + key, outputs: [key] })),
      }), /at least 7 more requests/)
      await call('commit_leaf', { rationale: 'Budget covers one implementation' })
      return
    }
    assert.equal(req.role, 'worker-leaf')
    await call('write_file', { path: '/work/output', content: '42' })
    await assert.rejects(() => call('request_split', {
      diagnostic: 'Two separable computations', discoveredFacts: 'Their results can be combined',
    }), /at least 6 more requests/)
    assert.equal(req.isComplete?.(), false)
    await call('submit', { handoffNote: 'Kept draft' })
  })
  const result = await new SpecTreeEngine({ store, runner, config, method: EMPTY_METHOD }).run({
    name: 'tight', goal: 'compute', outputs: ['output'], rootFeedback: 'private',
    inputsRef: store.putTextFiles('artifact', {}), rootVerifier: exactTextVerifier('output', '42'),
  })
  assert.equal(result.verdict, 'pass', result.error ?? undefined)
  assert.equal(result.nodes.length, 1)
})

void test('21. A truncated verifier author leaves a recoverable direct task with no false partition credit', async (t) => {
  const { store, cleanup } = makeTempStore()
  t.after(() => { store.close(); cleanup() })
  const runner = makeMockRunner(async (req, call) => {
    if (req.role === 'planner-expand') {
      await call('commit_partition', {
        rationale: 'Separate contracts',
        interfaces: { 'abi.txt': 'unactivated' },
        children: ['a', 'b'].map((key) => ({ key, goal: 'Produce ' + key, outputs: [key] })),
      })
      return
    }
    if (req.role === 'planner-verifier') {
      if (childKeyFromAssignment(req.assignment) === 'b') throw new SessionError([new RoleOutputLimit()], null)
      await call('commit_verifier', exactTextVerifier('a', '42'))
      return
    }
    assert.equal(req.role, 'worker-leaf')
    assert.equal(req.tools.some((tool) => tool.name === 'request_split'), false)
    assert.doesNotMatch(req.prompt, /report_spec_conflict|request_split|reopen_child|reopen_upstream|run_verifier/)
    assert.doesNotMatch(req.assignment, /abi.txt/)
    await call('write_file', { path: '/work/total', content: '84' })
    await call('submit', { handoffNote: 'Direct solution' })
  })
  const result = await new SpecTreeEngine({
    store, runner, config: { ...TEST_CONFIG, concurrency: 1 }, method: EMPTY_METHOD,
  }).run({
    name: 'author-limit', goal: 'Produce total', outputs: ['total'], rootFeedback: 'private',
    inputsRef: store.putTextFiles('artifact', {}), rootVerifier: exactTextVerifier('total', '84'),
  })
  assert.equal(result.verdict, 'pass', result.error ?? undefined)
  assert.equal(result.nodes.length, 1)
  const trajectory = buildAtifTrajectory(store, result.runId)
  assert.equal(trajectory.extra?.unlinked_subagents, undefined)
  const author = trajectory.subagent_trajectories?.find((s) => s.agent.extra?.role === 'planner-verifier')
  assert.equal((author?.extra?.spec_tree as { verifierChildKey?: string } | undefined)?.verifierChildKey, 'a')
  assert.deepEqual(buildFailureDigest(store, result.runId).nodes[0].stagedPartition, {
    outcome: 'verifier-output-limit', children: ['a', 'b'], admitted: ['a'],
  })
  assert.deepEqual(exportRunTrajectories(store, result.runId, { eligibleOnly: true }).map((s) => s.role), ['worker-leaf'])
  const root = store.getNode(result.rootNodeId)
  assert.ok(root.partitionFallback)
  const draft = store.readJson(root.partitionFallback.draftRef, partitionDraft)
  const failed = store.listSessions(result.runId).find((s) => s.outcome === 'failed')
  assert.equal(failed?.failureCode, 'output-limit')
  store.db.prepare("UPDATE sessions SET error='translated diagnostic' WHERE id=?").run(failed.id)
  root.kind = null
  root.partitionDraft = draft
  delete root.partitionFallback
  assert.equal(recoverStagedPartition(store, TEST_CONFIG, root), true)
  assert.equal(store.getNode(root.id).partitionFallback?.reason, 'verifier-output-limit')
})

void test('22. planner-verifier test_verifier dry-runs ephemeral witnesses without persisting candidateFiles', async (t) => {
  const { store, cleanup } = makeTempStore()
  t.after(() => { store.close(); cleanup() })
  let sawTestVerifier = false
  const runner = makeMockRunner(async (req, call) => {
    const node = store.getNode(req.nodeId)
    if (req.role === 'planner-expand' && node.key === 'root') {
      await call('commit_partition', {
        rationale: 'Two independent parts',
        children: [
          { key: 'alpha', goal: 'Write 42 to alpha.txt', outputs: ['alpha.txt'], dependsOn: [] },
          { key: 'beta', goal: 'Write ok to beta.txt', outputs: ['beta.txt'], dependsOn: [] },
        ],
      })
      return
    }
    if (req.role === 'planner-verifier') {
      const key = childKeyFromAssignment(req.assignment)
      if (key === 'alpha') {
        const spec = exactTextVerifier('alpha.txt', '42')
        await assert.rejects(
          call('test_verifier', {
            verifier: { command: ['/runtime/python3', '-c', 'print(1)'], files: { 'v.py': 'print("/candidate")' }, timeoutMs: 5000 },
            candidateFiles: {},
          }),
          /must execute a declared script file under \/verifier\//,
        )
        const toyPass = (await call('test_verifier', {
          verifier: spec,
          candidateFiles: { 'alpha.txt': '42\n' },
        })) as { passed: boolean; exitCode: number; executionError: string | null }
        assert.equal(toyPass.passed, true)
        assert.equal(toyPass.exitCode, 0)
        assert.equal(toyPass.executionError, null)
        assert.equal(req.isComplete?.(), false, 'test_verifier must not commit or conclude the turn')

        const badStub = (await call('test_verifier', {
          verifier: spec,
          candidateFiles: { 'alpha.txt': '99\n' },
        })) as { passed: boolean; exitCode: number; executionError: string | null }
        assert.equal(badStub.passed, false)
        assert.equal(badStub.exitCode, 10)
        assert.equal(badStub.executionError, null)
        sawTestVerifier = true
        await call('commit_verifier', spec)
      } else {
        await call('commit_verifier', exactTextVerifier('beta.txt', 'ok'))
      }
      return
    }
    if (req.role === 'planner-expand') {
      await call('commit_leaf', { rationale: 'leaf' })
      return
    }
    if (req.role === 'worker-leaf') {
      if (node.key === 'alpha') {
        // Ephemeral witness must NOT be persisted in /verifier or /work.
        const workListing = (await call('list_dir', { path: '/work' })) as { entries: { name: string }[] }
        assert.deepEqual(workListing.entries, [])
        const verifierListing = (await call('list_dir', { path: '/verifier' })) as { entries: { name: string }[] }
        assert.deepEqual(verifierListing.entries.map((e) => e.name), ['verify.py'])
        await call('write_file', { path: '/work/alpha.txt', content: '42\n' })
        await submitChild(call, 'alpha.txt', 'alpha delivered')
      } else {
        await call('write_file', { path: '/work/beta.txt', content: 'ok\n' })
        await submitChild(call, 'beta.txt', 'beta delivered')
      }
      return
    }
    const a = ((await call('read_file', { path: '/children/alpha/alpha.txt' })) as { text: string }).text.trim()
    const b = ((await call('read_file', { path: '/children/beta/beta.txt' })) as { text: string }).text.trim()
    await call('write_file', { path: '/work/final.txt', content: `${a}:${b}\n` })
    await call('submit', { handoffNote: 'combined' })
  })
  const res = await new SpecTreeEngine({ store, runner, config: TEST_CONFIG, method: EMPTY_METHOD }).run({
    name: 'test-verifier-tool',
    goal: 'Produce 42:ok',
    outputs: ['final.txt'],
    inputsRef: store.putTextFiles('artifact', {}),
    rootFeedback: 'private',
    rootVerifier: exactTextVerifier('final.txt', '42:ok'),
  })
  assert.equal(res.verdict, 'pass', res.error ?? undefined)
  assert.equal(sawTestVerifier, true)
  const alpha = res.nodes.find((n) => n.key === 'alpha')
  assert.deepEqual(Object.keys(alpha?.verifier.files ?? {}), ['verify.py'])
})

void test('23. Selective dependency-closure abort keeps unrelated slow sibling running on reopen_upstream', { timeout: 15_000 }, async (t) => {
  const { store, cleanup } = makeTempStore()
  t.after(() => { store.close(); cleanup() })
  let cRuns = 0
  let dRuns = 0
  let dAborted = false
  let cAborted = false
  const cStarted = Promise.withResolvers<undefined>()
  const dStarted = Promise.withResolvers<undefined>()
  const bReopened = Promise.withResolvers<undefined>()

  const runner = makeMockRunner(async (req, call) => {
    const node = store.getNode(req.nodeId)
    if (req.role === 'planner-expand' && node.key === 'root') {
      await call('commit_partition', {
        rationale: 'a -> b and a -> d; independent slow c',
        children: [
          { key: 'a', goal: 'Write a.txt', outputs: ['a.txt'], dependsOn: [] },
          { key: 'b', goal: 'Consume a into b.txt', outputs: ['b.txt'], dependsOn: ['a'] },
          { key: 'd', goal: 'Also consume a into d.txt', outputs: ['d.txt'], dependsOn: ['a'] },
          { key: 'c', goal: 'Independent slow c.txt', outputs: ['c.txt'], dependsOn: [] },
        ],
      })
      return
    }
    if (req.role === 'planner-verifier') {
      const key = childKeyFromAssignment(req.assignment)
      if (key === 'a') {
        await call('commit_verifier', pyVerifier(
          'import pathlib, sys\np = pathlib.Path("/candidate/a.txt")\nif not p.is_file() or not p.read_text().strip().startswith("v"): sys.exit(10)\n',
        ))
      } else {
        await call('commit_verifier', exactTextVerifier(`${key}.txt`, key === 'c' ? 'C' : `${key}-v2`))
      }
      return
    }
    if (req.role === 'planner-repair') {
      await call('commit_repair', {
        edits: [{ path: 'verify.py', oldText: '.startswith("v")', newText: ' == "v2"' }],
      })
      return
    }
    if (req.role === 'worker-leaf') {
      if (node.key === 'a') {
        await call('write_file', { path: '/work/a.txt', content: node.revision === 0 ? 'v1' : 'v2' })
        await submitChild(call, 'a.txt', `a rev ${String(node.revision)}`, 'bad')
      } else if (node.key === 'c') {
        cRuns++
        cStarted.resolve(undefined)
        await bReopened.promise
        // Give any abort propagation a tick to settle before checking c's signal.
        await new Promise((r) => setTimeout(r, 40))
        cAborted = req.signal.aborted
        req.signal.throwIfAborted()
        await call('write_file', { path: '/work/c.txt', content: 'C' })
        await submitChild(call, 'c.txt', 'c ok', 'bad')
      } else if (node.key === 'd') {
        dRuns++
        if (dRuns === 1) {
          dStarted.resolve(undefined)
          await new Promise<void>((_, reject) => {
            if (req.signal.aborted) {
              dAborted = true
              reject(new Error('d aborted'))
              return
            }
            req.signal.addEventListener('abort', () => {
              dAborted = true
              reject(new Error('d aborted'))
            }, { once: true })
          })
        }
        await call('write_file', { path: '/work/d.txt', content: 'd-v2' })
        await submitChild(call, 'd.txt', 'd ok', 'bad')
      } else if (node.key === 'b') {
        const aVal = ((await call('read_file', { path: '/upstream/a/a.txt' })) as { text: string }).text.trim()
        if (aVal !== 'v2') {
          await cStarted.promise
          await dStarted.promise
          await call('reopen_upstream', { upstreamKey: 'a', evidence: 'Need v2, got v1' })
          bReopened.resolve(undefined)
          return
        }
        await call('write_file', { path: '/work/b.txt', content: 'b-v2' })
        await submitChild(call, 'b.txt', 'b ok', 'bad')
      }
      return
    }
    await call('write_file', { path: '/work/final.txt', content: 'ok' })
    await call('submit', { handoffNote: 'done' })
  })

  const res = await new SpecTreeEngine({
    store,
    runner,
    config: { ...TEST_CONFIG, maxDepth: 1, concurrency: 4 },
    method: EMPTY_METHOD,
  }).run({
    name: 'selective-abort',
    goal: 'Deliver ok',
    outputs: ['final.txt'],
    inputsRef: store.putTextFiles('artifact', {}),
    rootFeedback: 'private',
    rootVerifier: exactTextVerifier('final.txt', 'ok'),
  })
  assert.equal(res.verdict, 'pass', res.error ?? undefined)
  assert.equal(cAborted, false, 'unrelated slow sibling c must NOT be aborted')
  assert.equal(cRuns, 1, 'unrelated sibling c must NOT be re-run after reopen_upstream')
  assert.equal(dAborted, true, 'dependent sibling d in dependency closure MUST be aborted')
  assert.equal(dRuns, 2, 'dependent sibling d must re-run after upstream a is repaired')
})

void test('24. Public submit returns structured outcomes across rejection, error, mutation-accepted, mutation-error, and pass', async (t) => {
  const { store, cleanup } = makeTempStore()
  t.after(() => { store.close(); cleanup() })

  const runScenario = async (maxRevisions: number) => {
    const runner = makeMockRunner(async (req, call) => {
      const node = store.getNode(req.nodeId)
      if (req.role === 'planner-expand' && node.key === 'root') {
        await call('commit_partition', {
          rationale: 'Two children',
          children: [
            { key: 'calc', goal: 'Write 42 to out.txt', outputs: ['out.txt'], dependsOn: [] },
            { key: 'tag', goal: 'Write ok to tag.txt', outputs: ['tag.txt'], dependsOn: [] },
          ],
        })
        return
      }
      if (req.role === 'planner-verifier') {
        const key = childKeyFromAssignment(req.assignment)
        if (key === 'calc') {
          await call('commit_verifier', pyVerifier([
            'import pathlib, sys',
            'p = pathlib.Path("/candidate/out.txt")',
            'if not p.is_file(): sys.exit(10)',
            'txt = p.read_text().strip()',
            'if txt == "CRASH": raise RuntimeError("boom")',
            'if txt in ("42", "WEAK_OK"): sys.exit(0)',
            'sys.exit(10)',
          ].join('\n')))
        } else {
          await call('commit_verifier', exactTextVerifier('tag.txt', 'ok'))
        }
        return
      }
      if (req.role === 'worker-leaf' && node.key === 'calc') {
        // 1. Verifier rejection (exit 10)
        await call('write_file', { path: '/work/out.txt', content: 'WRONG' })
        await call('write_file', { path: '/work/near-miss', content: 'BAD' })
        const rej = (await call('submit', {
          handoffNote: 'bad',
          mutation: { path: 'out.txt', replacement: 'near-miss', violation: 'wrong' },
        })) as Record<string, unknown>
        assert.equal(rej.submitted, false)
        assert.equal(rej.status, 'verifier-rejected')
        assert.equal(rej.passed, false)
        assert.equal(rej.exitCode, 10)
        assert.equal(req.isComplete?.(), false)

        // 2. Verifier execution error (exit 1)
        await call('write_file', { path: '/work/out.txt', content: 'CRASH' })
        const verErr = (await call('submit', {
          handoffNote: 'crash',
          mutation: { path: 'out.txt', replacement: 'near-miss', violation: 'wrong' },
        })) as Record<string, unknown>
        assert.equal(verErr.submitted, false)
        assert.equal(verErr.status, 'verifier-error')
        assert.equal(verErr.passed, false)
        assert.ok(verErr.executionError)

        // 3. Mutation verifier execution error (candidate passes, mutant crashes verifier)
        await call('write_file', { path: '/work/out.txt', content: '42' })
        await call('write_file', { path: '/work/crash-mut', content: 'CRASH' })
        const mutErr = (await call('submit', {
          handoffNote: 'mut crash',
          mutation: { path: 'out.txt', replacement: 'crash-mut', violation: 'triggers crash' },
        })) as { submitted: boolean; status: string; mutation: { status: string; executionError: string } }
        assert.equal(mutErr.submitted, false)
        assert.equal(mutErr.status, 'mutation-error')
        assert.equal(mutErr.mutation.status, 'error')
        assert.match(mutErr.mutation.executionError, /unexpected verifier exit 1/)

        // 4. Mutation accepted (with vs without repairs remaining)
        await call('write_file', { path: '/work/weak-mut', content: 'WEAK_OK' })
        const mutAcc = (await call('submit', {
          handoffNote: 'mut accepted',
          mutation: { path: 'out.txt', replacement: 'weak-mut', violation: 'weakly accepted' },
        })) as { submitted: boolean; status: string; nextAction?: string; feedback: string; mutation: { status: string; accepted: boolean } }
        assert.equal(mutAcc.submitted, false)
        assert.equal(mutAcc.status, 'mutation-accepted')
        assert.equal(mutAcc.mutation.status, 'accepted')
        assert.equal(mutAcc.mutation.accepted, true)
        if (maxRevisions > 0) {
          assert.equal(mutAcc.nextAction, 'report_spec_conflict')
        } else {
          assert.equal(mutAcc.nextAction, undefined)
          assert.match(mutAcc.feedback, /Repair limit reached/)
        }

        // 5. Real pass (mutant rejected with exit 10)
        const ok = (await call('submit', {
          handoffNote: '42 delivered',
          mutation: { path: 'out.txt', replacement: 'near-miss', violation: 'returns BAD instead of 42' },
        })) as { submitted: boolean; status: string; passed: boolean; mutation: { status: string; accepted: boolean } }
        assert.equal(ok.submitted, true)
        assert.equal(ok.status, 'submitted')
        assert.equal(ok.passed, true)
        assert.equal(ok.mutation.status, 'rejected')
        assert.equal(ok.mutation.accepted, false)
        return
      }
      if (req.role === 'worker-leaf') {
        await call('write_file', { path: '/work/tag.txt', content: 'ok' })
        await submitChild(call, 'tag.txt', 'ok')
        return
      }
      await call('write_file', { path: '/work/final.txt', content: '42' })
      await call('submit', { handoffNote: 'done' })
    })

    return new SpecTreeEngine({
      store,
      runner,
      config: { ...TEST_CONFIG, maxDepth: 1, maxRevisions },
      method: EMPTY_METHOD,
    }).run({
      name: `structured-submit-r${String(maxRevisions)}`,
      goal: 'Deliver 42',
      outputs: ['final.txt'],
      inputsRef: store.putTextFiles('artifact', {}),
      rootFeedback: 'private',
      rootVerifier: exactTextVerifier('final.txt', '42'),
    })
  }

  for (const maxRevisions of [1, 0]) {
    const res = await runScenario(maxRevisions)
    assert.equal(res.verdict, 'pass', res.error ?? undefined)
    const digest = buildFailureDigest(store, res.runId)
    const calcNode = res.nodes.find((n) => n.key === 'calc')
    const calcSession = digest.sessions.find((s) => s.nodeId === calcNode?.id && s.role === 'worker-leaf')
    assert.ok(calcSession)
    assert.equal(calcSession.toolSummary.argErrors, 0, 'domain outcomes must not be counted as argErrors')
    assert.equal(calcSession.toolSummary.failedVerifiers, 2, 'verifier-rejected + mutation-accepted')
    assert.equal(calcSession.toolSummary.verifierErrors, 2, 'verifier-error + mutation-error')
    const traces = readRunTraces(store, res.runId)
    const calcTrace = traces.get(calcSession.id)
    assert.ok(calcTrace)
    const statuses = [...calcTrace.toolResults.values()]
      .filter((r) => r.toolName === 'submit')
      .map((r) => r.submitOutcome?.status)
    assert.deepEqual(statuses, ['verifier-rejected', 'verifier-error', 'mutation-error', 'mutation-accepted', 'submitted'])
  }
})

void test('25. session_start persists causal parentSessionId across expand -> verifier -> worker -> repair -> worker', async (t) => {
  const { dir, store, cleanup } = makeTempStore()
  t.after(() => { store.close(); cleanup() })
  const runner = makeMockRunner(async (req, call) => {
    const node = store.getNode(req.nodeId)
    if (req.role === 'planner-expand' && node.key === 'root') {
      await call('commit_partition', {
        rationale: 'Split into x and y',
        children: [
          { key: 'x', goal: 'Write good to x.txt', outputs: ['x.txt'], dependsOn: [] },
          { key: 'y', goal: 'Write ok to y.txt', outputs: ['y.txt'], dependsOn: [] },
        ],
      })
    } else if (req.role === 'planner-verifier') {
      const key = childKeyFromAssignment(req.assignment)
      await call('commit_verifier', exactTextVerifier(`${key}.txt`, key === 'x' ? 'WRONG' : 'ok'))
    } else if (req.role === 'planner-expand') {
      await call('commit_leaf', { rationale: `leaf ${node.key}` })
    } else if (req.role === 'planner-repair') {
      await call('commit_repair', { edits: [{ path: 'verify.py', oldText: '"WRONG"', newText: '"good"' }] })
    } else if (req.role === 'worker-leaf' && node.key === 'x') {
      await call('write_file', { path: '/work/x.txt', content: 'good' })
      if (node.revision === 0) {
        await call('run_verifier', {})
        await call('report_spec_conflict', { evidence: 'Verifier checks WRONG instead of good.' })
      } else {
        await submitChild(call, 'x.txt', 'good delivered')
      }
    } else if (req.role === 'worker-leaf') {
      await call('write_file', { path: '/work/y.txt', content: 'ok' })
      await submitChild(call, 'y.txt', 'ok delivered')
    } else {
      await call('write_file', { path: '/work/final.txt', content: 'good:ok' })
      await call('submit', { handoffNote: 'done' })
    }
  })

  const res = await new SpecTreeEngine({ store, runner, config: TEST_CONFIG, method: EMPTY_METHOD }).run({
    name: 'causal-parent-session',
    goal: 'Deliver good:ok',
    outputs: ['final.txt'],
    inputsRef: store.putTextFiles('artifact', {}),
    rootFeedback: 'private',
    rootVerifier: exactTextVerifier('final.txt', 'good:ok'),
  })
  assert.equal(res.verdict, 'pass', res.error ?? undefined)

  const ro = Store.openReadOnly(dir)
  try {
    const sessions = ro.listSessions(res.runId)
    const starts = sessionStarts(ro, res.runId)
    const xNode = res.nodes.find((n) => n.key === 'x')
    assert.ok(xNode)
    const rootExpand = sessions.find((s) => s.nodeId === res.rootNodeId && s.role === 'planner-expand')
    const verifiers = sessions.filter((s) => s.role === 'planner-verifier')
    const xExpand = sessions.find((s) => s.nodeId === xNode.id && s.role === 'planner-expand')
    const xWorkers = sessions.filter((s) => s.nodeId === xNode.id && s.role === 'worker-leaf')
    const xRepair = sessions.find((s) => s.role === 'planner-repair')
    const rootIntegrate = sessions.find((s) => s.nodeId === res.rootNodeId && s.role === 'worker-integrate')
    assert.ok(rootExpand && xExpand && xRepair && rootIntegrate)
    assert.equal(verifiers.length, 2)
    assert.equal(xWorkers.length, 2)

    assert.equal(starts.get(rootExpand.id)?.parentSessionId, undefined)
    for (const v of verifiers) {
      assert.equal(starts.get(v.id)?.parentSessionId, rootExpand.id, 'verifier parent must be root expand')
    }
    assert.equal(starts.get(xExpand.id)?.parentSessionId, rootExpand.id, 'child expand parent must be root expand')
    assert.equal(starts.get(xWorkers[0].id)?.parentSessionId, xExpand.id, 'worker rev 0 parent must be child expand')
    assert.equal(starts.get(xRepair.id)?.parentSessionId, xWorkers[0].id, 'repair parent must be worker rev 0')
    assert.equal(starts.get(xWorkers[1].id)?.parentSessionId, xRepair.id, 'worker rev 1 parent must be repair')
    assert.equal(starts.get(rootIntegrate.id)?.parentSessionId, rootExpand.id, 'integrate parent must be root expand')
  } finally {
    ro.close()
  }
})

void test('26. Depth-2 reopen_upstream drains in-flight grandchildren before repair, classifies cancellation, and preserves parentSessionId', { timeout: 15_000 }, async (t) => {
  const { store, cleanup } = makeTempStore()
  t.after(() => { store.close(); cleanup() })
  const leftStarted = Promise.withResolvers<undefined>()
  const rightStarted = Promise.withResolvers<undefined>()
  let rightDrainedBeforeRepair = false
  let rightRev0Settled = false
  let rightRuns = 0
  let leftRuns = 0

  const runner = makeMockRunner(async (req, call) => {
    const node = store.getNode(req.nodeId)
    if (req.role === 'planner-expand') {
      if (node.key === 'root') {
        await call('commit_partition', {
          rationale: 'a feeds composite group and leaf b',
          children: [
            { key: 'a', goal: 'Write v2 into a.txt', outputs: ['a.txt'], dependsOn: [] },
            { key: 'group', goal: 'Combine left+right using a', outputs: ['group.txt'], dependsOn: ['a'] },
            { key: 'b', goal: 'Verify a into b.txt', outputs: ['b.txt'], dependsOn: ['a'] },
          ],
        })
      } else if (node.key === 'group') {
        await call('commit_partition', {
          rationale: 'Two parallel grandchildren',
          children: [
            { key: 'left', goal: 'Write left.txt', outputs: ['left.txt'], dependsOn: [] },
            { key: 'right', goal: 'Write right.txt', outputs: ['right.txt'], dependsOn: [] },
          ],
        })
      } else {
        await call('commit_leaf', { rationale: `leaf ${node.key}` })
      }
      return
    }
    if (req.role === 'planner-verifier') {
      const key = childKeyFromAssignment(req.assignment)
      if (key === 'a') {
        await call('commit_verifier', pyVerifier(
          'import pathlib, sys\np = pathlib.Path("/candidate/a.txt")\nif not p.is_file() or not p.read_text().strip().startswith("v"): sys.exit(10)\n',
        ))
      } else {
        await call('commit_verifier', exactTextVerifier(`${key}.txt`, key === 'group' ? 'LR-v2' : `${key}-ok`))
      }
      return
    }
    if (req.role === 'planner-repair') {
      rightDrainedBeforeRepair = rightRev0Settled
      await call('commit_repair', {
        edits: [{ path: 'verify.py', oldText: '.startswith("v")', newText: ' == "v2"' }],
      })
      return
    }
    if (req.role === 'worker-leaf') {
      if (node.key === 'a') {
        await call('write_file', { path: '/work/a.txt', content: node.revision === 0 ? 'v1' : 'v2' })
        await submitChild(call, 'a.txt', `a rev ${String(node.revision)}`, 'bad')
      } else if (node.key === 'left') {
        leftRuns++
        if (leftRuns === 1) {
          leftStarted.resolve(undefined)
          await new Promise<void>((_, reject) => {
            const onAbort = () => { reject(req.signal.reason instanceof Error ? req.signal.reason : new Error(String(req.signal.reason))) }
            if (req.signal.aborted) { onAbort(); return }
            req.signal.addEventListener('abort', onAbort, { once: true })
          })
        }
        await call('write_file', { path: '/work/left.txt', content: 'left-ok' })
        await submitChild(call, 'left.txt', 'left ok', 'bad')
      } else if (node.key === 'right') {
        rightRuns++
        if (rightRuns === 1) {
          rightStarted.resolve(undefined)
          await new Promise<void>((resolve) => {
            if (req.signal.aborted) { resolve(); return }
            req.signal.addEventListener('abort', () => { resolve() }, { once: true })
          })
          // Simulate slow sandbox cleanup that outlives fast sibling `left`.
          await new Promise((r) => setTimeout(r, 80))
          rightRev0Settled = true
          req.signal.throwIfAborted()
        }
        await call('write_file', { path: '/work/right.txt', content: 'right-ok' })
        await submitChild(call, 'right.txt', 'right ok', 'bad')
      } else if (node.key === 'b') {
        const aVal = ((await call('read_file', { path: '/upstream/a/a.txt' })) as { text: string }).text.trim()
        if (aVal !== 'v2') {
          await leftStarted.promise
          await rightStarted.promise
          await call('reopen_upstream', { upstreamKey: 'a', evidence: 'Need v2, got v1' })
          return
        }
        await call('write_file', { path: '/work/b.txt', content: 'b-ok' })
        await submitChild(call, 'b.txt', 'b ok', 'bad')
      }
      return
    }
    if (node.key === 'group') {
      await call('write_file', { path: '/work/group.txt', content: 'LR-v2' })
      await submitChild(call, 'group.txt', 'group ok', 'bad')
      return
    }
    await call('write_file', { path: '/work/final.txt', content: 'done' })
    await call('submit', { handoffNote: 'done' })
  })

  const res = await new SpecTreeEngine({
    store,
    runner,
    config: { ...TEST_CONFIG, maxDepth: 2, concurrency: 4 },
    method: EMPTY_METHOD,
  }).run({
    name: 'depth2-reopen-drain',
    goal: 'Deliver done',
    outputs: ['final.txt'],
    inputsRef: store.putTextFiles('artifact', {}),
    rootFeedback: 'private',
    rootVerifier: exactTextVerifier('final.txt', 'done'),
  })

  assert.equal(res.verdict, 'pass', res.error ?? undefined)
  assert.equal(rightDrainedBeforeRepair, true, 'slow grandchild MUST drain before parent runs repair/invalidation')
  const digest = buildFailureDigest(store, res.runId)
  const failedGrandchildren = digest.sessions.filter((s) => s.outcome === 'failed')
  assert.ok(failedGrandchildren.length >= 2)
  for (const s of failedGrandchildren) {
    assert.equal(s.failure, 'sibling-cancellation', `Expected sibling-cancellation for ${s.error ?? ''}`)
  }
  const sessions = store.listSessions(res.runId)
  const starts = sessionStarts(store, res.runId)
  const repair = sessions.find((s) => s.role === 'planner-repair')
  const groupNode = res.nodes.find((n) => n.key === 'group')
  const groupIntegrate = sessions.find((s) => s.nodeId === groupNode?.id && s.role === 'worker-integrate')
  assert.ok(repair && groupIntegrate)
  assert.equal(starts.get(groupIntegrate.id)?.parentSessionId, repair.id, 'invalidated composite integrate must link to repair')
})

void test('27. Concurrent reopen_upstream escalations from two siblings both repair without dropping the second', { timeout: 15_000 }, async (t) => {
  const { store, cleanup } = makeTempStore()
  t.after(() => { store.close(); cleanup() })
  const b1Started = Promise.withResolvers<undefined>()
  const b2Started = Promise.withResolvers<undefined>()
  const b1Reopened = Promise.withResolvers<undefined>()
  let b1Runs = 0
  let b2Runs = 0
  let repairs = 0

  const runner = makeMockRunner(async (req, call) => {
    const node = store.getNode(req.nodeId)
    if (req.role === 'planner-expand' && node.key === 'root') {
      await call('commit_partition', {
        rationale: 'Two independent chains a1->b1 and a2->b2',
        children: [
          { key: 'a1', goal: 'Write a1', outputs: ['a1.txt'], dependsOn: [] },
          { key: 'a2', goal: 'Write a2', outputs: ['a2.txt'], dependsOn: [] },
          { key: 'b1', goal: 'Consume a1', outputs: ['b1.txt'], dependsOn: ['a1'] },
          { key: 'b2', goal: 'Consume a2', outputs: ['b2.txt'], dependsOn: ['a2'] },
        ],
      })
      return
    }
    if (req.role === 'planner-verifier') {
      const key = childKeyFromAssignment(req.assignment)
      if (key === 'a1' || key === 'a2') {
        await call('commit_verifier', pyVerifier(
          `import pathlib, sys\np = pathlib.Path("/candidate/${key}.txt")\nif not p.is_file() or not p.read_text().strip().startswith("v"): sys.exit(10)\n`,
        ))
      } else {
        await call('commit_verifier', exactTextVerifier(`${key}.txt`, `${key}-ok`))
      }
      return
    }
    if (req.role === 'planner-repair') {
      repairs++
      await call('commit_repair', {
        edits: [{ path: 'verify.py', oldText: '.startswith("v")', newText: ' == "v2"' }],
      })
      return
    }
    if (req.role === 'worker-leaf') {
      if (node.key === 'a1' || node.key === 'a2') {
        await call('write_file', { path: `/work/${node.key}.txt`, content: node.revision === 0 ? 'v1' : 'v2' })
        await submitChild(call, `${node.key}.txt`, `${node.key} rev ${String(node.revision)}`, 'bad')
      } else if (node.key === 'b1') {
        b1Runs++
        const val = ((await call('read_file', { path: '/upstream/a1/a1.txt' })) as { text: string }).text.trim()
        if (val !== 'v2') {
          b1Started.resolve(undefined)
          await b2Started.promise
          await call('reopen_upstream', { upstreamKey: 'a1', evidence: 'a1 needs v2' })
          b1Reopened.resolve(undefined)
          return
        }
        await call('write_file', { path: '/work/b1.txt', content: 'b1-ok' })
        await submitChild(call, 'b1.txt', 'b1 ok', 'bad')
      } else if (node.key === 'b2') {
        b2Runs++
        const val = ((await call('read_file', { path: '/upstream/a2/a2.txt' })) as { text: string }).text.trim()
        if (val !== 'v2') {
          b2Started.resolve(undefined)
          await b1Started.promise
          await b1Reopened.promise
          await new Promise((r) => setTimeout(r, 30))
          await call('reopen_upstream', { upstreamKey: 'a2', evidence: 'a2 needs v2' })
          return
        }
        await call('write_file', { path: '/work/b2.txt', content: 'b2-ok' })
        await submitChild(call, 'b2.txt', 'b2 ok', 'bad')
      }
      return
    }
    await call('write_file', { path: '/work/final.txt', content: 'ok' })
    await call('submit', { handoffNote: 'done' })
  })

  const res = await new SpecTreeEngine({
    store,
    runner,
    config: { ...TEST_CONFIG, maxDepth: 1, concurrency: 4 },
    method: EMPTY_METHOD,
  }).run({
    name: 'concurrent-reopen-upstream',
    goal: 'Deliver ok',
    outputs: ['final.txt'],
    inputsRef: store.putTextFiles('artifact', {}),
    rootFeedback: 'private',
    rootVerifier: exactTextVerifier('final.txt', 'ok'),
  })

  assert.equal(res.verdict, 'pass', res.error ?? undefined)
  assert.equal(repairs, 2)
  assert.equal(res.nodes.find((n) => n.key === 'a1')?.revision, 1)
  assert.equal(res.nodes.find((n) => n.key === 'a2')?.revision, 1)
  assert.equal(b1Runs, 2, 'b1 must run exactly twice')
  assert.equal(b2Runs, 2, 'b2 must NOT be dropped and re-run a third time')
})

void test('28. Composite pendingConflict repair preserves parentSessionId and typo submit preserves acceptedMutationRef', async (t) => {
  const { store, cleanup } = makeTempStore()
  t.after(() => { store.close(); cleanup() })
  let sawDualReplay = false

  const runner = makeMockRunner(async (req, call) => {
    const node = store.getNode(req.nodeId)
    if (req.role === 'planner-expand') {
      if (node.key === 'root') {
        await call('commit_partition', {
          rationale: 'Composite group + leaf peer',
          children: [
            { key: 'group', goal: 'Write 42 into g.txt', outputs: ['g.txt'], dependsOn: [] },
            { key: 'peer', goal: 'Write ok into p.txt', outputs: ['p.txt'], dependsOn: [] },
          ],
        })
      } else if (node.key === 'group') {
        await call('commit_partition', {
          rationale: 'Split group into g1 and g2',
          children: [
            { key: 'g1', goal: 'Write 40', outputs: ['g1.txt'], dependsOn: [] },
            { key: 'g2', goal: 'Write 2', outputs: ['g2.txt'], dependsOn: [] },
          ],
        })
      } else {
        await call('commit_leaf', { rationale: `leaf ${node.key}` })
      }
      return
    }
    if (req.role === 'planner-verifier') {
      const key = childKeyFromAssignment(req.assignment)
      if (key === 'group') {
        await call('commit_verifier', pyVerifier(
          'import pathlib, sys\np = pathlib.Path("/candidate/g.txt")\ntry:\n    assert int(p.read_text().strip()) > 0\nexcept Exception:\n    sys.exit(10)\n',
        ))
      } else {
        await call('commit_verifier', exactTextVerifier(`${key === 'peer' ? 'p' : key}.txt`, key === 'g1' ? '40' : key === 'g2' ? '2' : 'ok'))
      }
      return
    }
    if (req.role === 'planner-repair') {
      const replay = (await call('commit_repair', {
        edits: [{ path: 'verify.py', oldText: '> 0', newText: '== 42' }],
      })) as { mutationReplayRef?: string }
      sawDualReplay = typeof replay.mutationReplayRef === 'string'
      return
    }
    if (req.role === 'worker-leaf') {
      const file = node.key === 'peer' ? 'p.txt' : `${node.key}.txt`
      const val = node.key === 'g1' ? '40' : node.key === 'g2' ? '2' : 'ok'
      await call('write_file', { path: `/work/${file}`, content: val })
      await submitChild(call, file, `${node.key} ok`, 'bad')
      return
    }
    if (node.key === 'group') {
      await call('write_file', { path: '/work/g.txt', content: '42' })
      if (node.revision === 0) {
        await call('write_file', { path: '/work/near-miss', content: '7' })
        const mutAcc = (await call('submit', {
          handoffNote: 'try 42',
          mutation: { path: 'g.txt', replacement: 'near-miss', violation: 'Returns 7 instead of 42' },
        })) as { status: string }
        assert.equal(mutAcc.status, 'mutation-accepted')
        // Retried submit with a typo replacement throws ToolArgsError on the reused candidate;
        // acceptedMutationRef must survive for the subsequent report_spec_conflict!
        await assert.rejects(
          call('submit', {
            handoffNote: 'typo retry',
            mutation: { path: 'g.txt', replacement: 'nonexistent-file', violation: 'typo' },
          }),
          /Declared output is missing/,
        )
        await call('report_spec_conflict', { evidence: 'Verifier only checks > 0 and accepted 7.' })
        return
      }
      await submitChild(call, 'g.txt', 'group 42', '7')
      return
    }
    await call('write_file', { path: '/work/final.txt', content: '42:ok' })
    await call('submit', { handoffNote: 'done' })
  })

  const res = await new SpecTreeEngine({
    store,
    runner,
    config: { ...TEST_CONFIG, maxDepth: 2, concurrency: 4 },
    method: EMPTY_METHOD,
  }).run({
    name: 'composite-repair-parent-session',
    goal: 'Deliver 42:ok',
    outputs: ['final.txt'],
    inputsRef: store.putTextFiles('artifact', {}),
    rootFeedback: 'private',
    rootVerifier: exactTextVerifier('final.txt', '42:ok'),
  })

  assert.equal(res.verdict, 'pass', res.error ?? undefined)
  assert.equal(sawDualReplay, true, 'acceptedMutationRef must survive ToolArgsError on reused candidate')
  const sessions = store.listSessions(res.runId)
  const starts = sessionStarts(store, res.runId)
  const groupNode = res.nodes.find((n) => n.key === 'group')
  assert.ok(groupNode)
  const groupIntegrates = sessions.filter((s) => s.nodeId === groupNode.id && s.role === 'worker-integrate')
  const groupRepair = sessions.find((s) => s.role === 'planner-repair')
  assert.equal(groupIntegrates.length, 2)
  assert.ok(groupRepair)
  assert.equal(starts.get(groupRepair.id)?.parentSessionId, groupIntegrates[0].id)
  assert.equal(starts.get(groupIntegrates[1].id)?.parentSessionId, groupRepair.id, 'composite worker-integrate rev 1 must link to planner-repair')
  const atif = buildAtifTrajectory(store, res.runId)
  assert.equal(atif.extra?.unlinked_subagents, undefined)
})

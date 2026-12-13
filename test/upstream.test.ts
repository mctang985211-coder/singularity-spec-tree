import assert from 'node:assert/strict'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test, { type TestContext } from 'node:test'
import type { ToolRunContext } from '@deepseek-ai/dsh-tools'
import { SpecTreeEngine } from '../src/engine.ts'
import type { SessionRequest, SessionRunner } from '../src/llm.ts'
import { sessionStarts } from '../src/provenance.ts'
import { methodBundle, runConfig, verifierReceipt } from '../src/schema.ts'
import { Store } from '../src/store.ts'
import { checkChildMounts } from '../src/upstream.ts'
import { submitChild } from './submit.ts'

function testStore(t: TestContext) {
  const dir = mkdtempSync(join(tmpdir(), 'spec-tree-upstream-'))
  const store = new Store(dir)
  t.after(() => {
    store.close()
    rmSync(dir, { recursive: true, force: true })
  })
  return store
}

const model = {
  provider: 'mock', model: 'mock', effort: 'high', contextTokens: 128_000,
  outputTokens: 4096, toolCalls: 16, wallMs: 10_000,
}
const config = runConfig.parse({
  models: { planner: model, worker: model },
  budget: { requests: 64, tokens: 1_000_000, wallMs: 45_000 },
  maxDepth: 3,
  maxRevisions: 1,
  concurrency: 1,
})
const method = methodBundle.parse({})

function callTool(req: SessionRequest, name: string, args: Record<string, unknown>) {
  const def = req.tools.find((tool) => tool.name === name)
  assert.ok(def, `Missing tool ${name} on ${req.role}`)
  const context = { signal: req.signal, concludeTurn() {} } as unknown as ToolRunContext
  return def.execute(args, context)
}

function verifier(commands: string[]) {
  return {
    command: ['/bin/sh', '/verifier/check.sh'],
    files: { 'check.sh': ['set -e', ...commands, ''].join('\n') },
    timeoutMs: 5000,
  }
}

function check(file: string, expected: string, setup: string[] = []) {
  return verifier([
    ...setup,
    `test -f /candidate/${file} || exit 10`,
    `test "$(cat /candidate/${file})" = "${expected}" || exit 10`,
  ])
}

void test('child mount validation distinguishes public inputs, inherited and direct dependencies', () => {
  const child = { key: 'consumer', dependsOn: ['direct'], goal: 'Read /inherited/1/numbers.json' }
  assert.throws(() => { checkChildMounts(child, []) }, /Static inputs remain/)
  assert.throws(() => { checkChildMounts({ ...child, goal: 'Read /upstream/direct-extra/a' }, []) }, /unavailable/)
  checkChildMounts({ ...child, goal: 'Use /input/a, /inherited/1/base/x and /upstream/direct/x.' }, ['1/base'])
})

void test('nested Workers and verifiers see scoped upstreams and rebuild after ancestor repair', async (t) => {
  const store = testStore(t)
  const executions = new Map<string, number>()
  const branch: Partial<Record<string, [key: string, file: string, dependsOn?: string[]][]>> = {
    '0:root': [['source', 'same.txt'], ['consumer', 'result.txt', ['source']], ['independent', 'separate.txt']],
    '1:source': [['seed', 'seed.txt'], ['meta', 'meta.txt']],
    '1:consumer': [['source', 'same.txt'], ['phase', 'phase.txt', ['source']]],
    '2:phase': [['source', 'same.txt'], ['combine', 'combine.txt', ['source']]],
  }
  const rootSource = '/inherited/1/source'
  const middleSource = '/inherited/2/source'
  const directSource = '/upstream/source'
  const combine = `$(cat ${rootSource}/same.txt)-$(cat ${middleSource}/same.txt)-$(cat ${directSource}/same.txt)`
  let oldDelivery: string | null = null
  let oldReceipt: string | null = null
  const runner: SessionRunner = async (req) => {
    const node = store.getNode(req.nodeId)
    const id = `${String(node.depth)}:${node.key}`
    if (req.role === 'planner-expand' || req.role.startsWith('worker-')) {
      if (node.parentId === null) assert.doesNotMatch(req.assignment, /## Parent goal/)
      else {
        const parent = store.getNode(node.parentId)
        assert.ok(req.assignment.includes(`## Parent goal (context only)\n${parent.goal}\n\n## Goal\n${node.goal}`))
      }
    }
    if (req.role === 'worker-integrate') {
      for (const childId of node.children) {
        const child = store.getNode(childId)
        assert.ok(req.assignment.includes(`"goal":${JSON.stringify(child.goal)}`))
      }
    }
    const call = (name: string, args: Record<string, unknown>) => callTool(req, name, args)
    const run = async (script: string) => {
      const result = await call('run_command', { argv: ['/bin/sh', '-ec', script] }) as { exitCode: number; stderr: string }
      assert.equal(result.exitCode, 0, result.stderr)
    }
    const write = async (file: string, content: string) => {
      await call('write_file', { path: `/work/${file}`, content })
    }

    switch (req.role) {
      case 'planner-expand': {
        if (id === '1:consumer') {
          assert.match(req.assignment, /"path": "\/upstream\/source"/)
          assert.match(req.assignment, /"childPath": "\/inherited\/1\/source"/)
        }
        if (id === '2:phase') {
          assert.ok(req.assignment.includes(rootSource))
          assert.ok(req.assignment.includes(directSource))
          assert.match(req.assignment, /Publish same\.txt at depth 1/)
          assert.match(req.assignment, /Publish same\.txt at depth 2/)
        }
        const children = branch[id]
        if (!children) {
          await call('commit_leaf', { rationale: 'One bounded output' })
        } else {
          await call('commit_partition', {
            rationale: 'Separate local outputs with declared dependency edges',
            children: children.map(([key, file, dependsOn]) => ({
              key, goal: `Publish ${file} at depth ${String(node.depth + 1)}`, outputs: [file], dependsOn,
            })),
          })
        }
        break
      }
      case 'planner-verifier': {
        const key = /"key": "([^"]+)"/.exec(req.assignment)?.[1]
        assert.ok(key)
        const child = branch[id]?.find(([name]) => name === key)
        assert.ok(child)
        const [, file] = child
        let spec = check(file, key)
        if (id === '0:root' && key === 'source') {
          spec = check(file, 'stale')
        } else if (key === 'consumer') {
          spec = check(file, `$(cat ${directSource}/same.txt)-middle-deep`, [`test -d ${directSource}`])
        } else if (id === '1:consumer') {
          assert.ok(req.assignment.includes(rootSource))
          const base = [`test -d ${rootSource}`]
          spec = key === 'source'
            ? check(file, 'middle', base)
            : check(file, `$(cat ${rootSource}/same.txt)-$(cat ${directSource}/same.txt)-deep`, base)
        } else if (id === '2:phase') {
          assert.ok(req.assignment.includes(rootSource))
          assert.ok(req.assignment.includes(middleSource))
          const inherited = [`test -d ${rootSource}`, `test -d ${middleSource}`]
          spec = key === 'source' ? check(file, 'deep', inherited) : check(file, combine, [
            ...inherited,
            `test -d ${directSource}`,
            'if test -f /candidate/combine.txt; then test "$(cat /assembled/same.txt)" = deep || exit 10; fi',
          ])
        }
        await call('commit_verifier', spec)
        break
      }
      case 'planner-repair':
        assert.equal(id, '0:root')
        await call('commit_repair', { edits: [{ path: 'check.sh', oldText: '"stale"', newText: '"fresh"' }] })
        break
      case 'worker-leaf':
      case 'worker-integrate': {
        executions.set(id, (executions.get(id) ?? 0) + 1)
        if (executions.get(id) === 2) {
          assert.match(req.assignment, /unverified files from an earlier attempt/)
          assert.equal(node.deliveryRef, null, id)
          assert.equal(node.receiptRef, null, id)
          if (id === '1:consumer') {
            const draft = await call('read_file', { path: '/work/repair-note.txt' }) as { text: string }
            assert.equal(draft.text, 'newer explicit consumer draft')
          } else if (['1:source', '2:phase', '3:combine'].includes(id)) {
            const stale = await call('run_verifier', {}) as { passed: boolean; exitCode: number }
            assert.equal(stale.passed, false, id)
            assert.equal(stale.exitCode, 10, id)
          }
        }
        switch (id) {
          case '0:root':
            await run('cat /children/consumer/result.txt /children/independent/separate.txt > /work/final.txt')
            break
          case '1:source':
            await write('same.txt', node.revision === 0 ? 'stale' : 'fresh')
            break
          case '1:consumer': {
            const result = await call('read_file', { path: `${directSource}/same.txt` }) as { text: string }
            if (result.text === 'stale') {
              const source = store.listNodes(req.runId).find((n) => n.depth === 1 && n.key === 'source')
              assert.ok(source?.deliveryRef)
              oldDelivery = source.deliveryRef
              const descendant = store.listNodes(req.runId).find((n) => n.key === 'combine')
              assert.ok(descendant?.receiptRef)
              oldReceipt = descendant.receiptRef
              await run('test "$(cat /children/phase/phase.txt)" = stale-middle-deep')
              await write('repair-note.txt', 'newer explicit consumer draft')
              await call('reopen_upstream', { upstreamKey: 'source', evidence: 'The root source must deliver fresh data.' })
              return { trace: null }
            }
            await run('cat /children/phase/phase.txt > /work/result.txt')
            break
          }
          case '2:source':
            await write('same.txt', 'middle')
            break
          case '2:phase':
            await run('cat /children/combine/combine.txt > /work/phase.txt')
            break
          case '3:source':
            await write('same.txt', 'deep')
            break
          case '3:combine':
            assert.ok(req.assignment.includes(rootSource))
            assert.ok(req.assignment.includes(middleSource))
            await assert.rejects(() => call('write_file', {
              path: `${rootSource}/same.txt`, content: 'mutation',
            }), /read-only file system/i)
            await run(`printf '%s' "${combine}" > /work/combine.txt`)
            break
          default:
            await write(node.outputs[0], node.key)
        }
        if (node.parentId) await submitChild(call, node.outputs[0], `Delivered ${id}`)
        else await call('submit', { handoffNote: `Delivered ${id}` })
        break
      }
      default:
        assert.fail(`Unexpected role ${req.role}`)
    }
    return { trace: null }
  }

  const result = await new SpecTreeEngine({ store, runner, config, method }).run({
    name: 'recursive-upstream', goal: 'Deliver the layered result and independent output',
    outputs: ['final.txt'], inputsRef: store.putTextFiles('artifact', {}),
    rootVerifier: check('final.txt', 'fresh-middle-deepindependent'),
    rootFeedback: 'private',
  })
  assert.equal(result.verdict, 'pass', result.error ?? undefined)
  for (const key of ['1:source', '1:consumer', '2:source', '2:phase', '3:source', '3:combine']) {
    assert.equal(executions.get(key), 2, key)
  }
  for (const key of ['1:independent', '2:seed', '2:meta']) {
    assert.equal(executions.get(key), 1, key)
  }
  const rootProducer = result.nodes.find((n) => n.key === 'source' && n.depth === 1)
  const middleProducer = result.nodes.find((n) => n.key === 'source' && n.depth === 2)
  const combined = result.nodes.find((n) => n.key === 'combine')
  assert.equal(rootProducer?.revision, 1)
  assert.ok(oldDelivery)
  assert.ok(oldReceipt)
  assert.ok(combined?.receiptRef)
  assert.equal(store.readArtifactTextFiles(oldDelivery).inlined['same.txt'], 'stale')
  assert.equal(store.readJson(oldReceipt, verifierReceipt).inheritedRefs?.['1/source'], oldDelivery)
  const receipt = store.readJson(combined.receiptRef, verifierReceipt)
  const starts = sessionStarts(store, result.runId)
  assert.ok(starts.size > 0)
  const leafSessions = store.listSessions(result.runId).filter((s) => s.nodeId === combined.id && s.role === 'worker-leaf')
  assert.deepEqual(
    leafSessions.map((s) => starts.get(s.id)?.mounts?.find((m) => m.path === rootSource)?.deliveryRef),
    [oldDelivery, rootProducer.deliveryRef],
  )
  assert.equal(receipt.upstreamRefs?.source, result.nodes.find((n) => n.key === 'source' && n.depth === 3)?.deliveryRef)
  assert.deepEqual(receipt.inheritedRefs, {
    '1/source': rootProducer.deliveryRef,
    '2/source': middleProducer?.deliveryRef,
  })
})

void test('verifier authoring requires its staged partition to remain persisted until activation', async (t) => {
  const store = testStore(t)
  let authored = 0
  const runner: SessionRunner = async (req) => {
    if (req.role === 'planner-expand') {
      await callTool(req, 'commit_partition', {
        rationale: 'Two independent files',
        children: ['first', 'second'].map((key) => ({ key, goal: `Write ${key}`, outputs: [`${key}.txt`] })),
      })
    } else {
      assert.equal(req.role, 'planner-verifier')
      const key = /"key": "([^"]+)"/.exec(req.assignment)?.[1]
      assert.ok(key)
      await callTool(req, 'commit_verifier', check(`${key}.txt`, key))
      if (++authored === 2) {
        const persisted = store.getNode(req.nodeId)
        delete persisted.partitionDraft
        store.saveNode(persisted)
      }
    }
    return { trace: null }
  }
  const result = await new SpecTreeEngine({ store, runner, config, method }).run({
    name: 'missing-staged-partition', goal: 'Two files',
    outputs: ['first.txt', 'second.txt'], inputsRef: store.putTextFiles('artifact', {}),
    rootVerifier: check('first.txt', 'first'), rootFeedback: 'private',
  })
  assert.equal(authored, 2)
  assert.equal(result.verdict, 'error')
  assert.match(result.error ?? '', /Missing staged partition/)
  assert.equal(result.nodes.length, 1)
  assert.equal(result.nodes[0].kind, null)
})

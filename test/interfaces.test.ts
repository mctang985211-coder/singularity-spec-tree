import assert from 'node:assert/strict'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import type { ToolRunContext } from '@deepseek-ai/dsh-tools'
import { SpecTreeEngine } from '../src/engine.ts'
import type { SessionRunner } from '../src/llm.ts'
import { methodBundle, runConfig } from '../src/schema.ts'
import { Store } from '../src/store.ts'
import { submitChild } from './submit.ts'

const model = {
  provider: 'mock',
  model: 'mock',
  effort: 'high',
  contextTokens: 128_000,
  outputTokens: 4096,
  toolCalls: 16,
  wallMs: 10_000,
}

function verifier(commands: string[]) {
  return {
    command: ['/bin/sh', '/verifier/check.sh'],
    files: { 'check.sh': commands.join('\n') + '\n' },
    timeoutMs: 5000,
  }
}

void test('recursive partitions freeze incoming interfaces and expose child interfaces only to integration', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'spec-tree-interfaces-'))
  const store = new Store(dir)
  t.after(() => {
    store.close()
    rmSync(dir, { recursive: true, force: true })
  })
  const stagedRefs = new Map<string, string>()
  const children = (keys: string[]) => keys.map((key) => ({ key, goal: `Produce ${key}`, outputs: [`${key}.txt`] }))
  const runner: SessionRunner = async (req) => {
    const node = store.getNode(req.nodeId)
    const call = (name: string, args: Record<string, unknown>) => {
      const def = req.tools.find((tool) => tool.name === name)
      assert.ok(def, `Missing tool ${name} on ${req.role} for ${node.key}`)
      const context = { signal: req.signal, concludeTurn() {} } as unknown as ToolRunContext
      return def.execute(args, context)
    }
    const run = async (script: string) => {
      const result = await call('run_command', { argv: ['/bin/sh', '-ec', script] }) as { exitCode: number; stderr: string }
      assert.equal(result.exitCode, 0, result.stderr)
    }

    if (req.role === 'planner-expand') {
      if (node.key === 'peer') {
        await call('commit_leaf', { rationale: 'One output' })
        return { trace: null }
      }
      const outline = {
        rationale: 'Separate independently verified outputs',
        children: children(node.key === 'root' ? ['group', 'peer'] : ['left', 'right']),
      }
      if (node.key === 'group') {
        assert.equal(node.interfaceRef, stagedRefs.get('root'))
        for (const overlap of ['contracts/root.txt', 'contracts', 'contracts/root.txt/extra']) {
          await assert.rejects(
            () => call('commit_partition', { ...outline, interfaces: { [overlap]: 'unexpected' } }),
            /overlaps shared interface file/,
          )
          assert.equal(store.getNode(node.id).partitionDraft, undefined)
        }
        await assert.rejects(() => call('commit_partition', {
          ...outline, interfaces: { 'extra': 'file', 'extra/nested': 'nested file' },
        }), /overlaps shared interface file/)
      }
      await call('commit_partition', {
        ...outline,
        interfaces: { [`contracts/${node.key}.txt`]: `Published ${node.key} ABI\n` },
      })
      const ref = store.getNode(node.id).partitionDraft?.interfaceRef
      assert.ok(ref)
      stagedRefs.set(node.key, ref)
    } else if (req.role === 'planner-verifier') {
      const match = /"key": "([^"]+)"/.exec(req.assignment)
      assert.ok(match)
      const key = match[1]
      const commands = ['set -e', 'test "$(cat /interface/contracts/root.txt)" = "Published root ABI"']
      commands.push(node.key === 'root'
        ? 'test ! -e /interface/contracts/group.txt'
        : 'test "$(cat /interface/contracts/group.txt)" = "Published group ABI"')
      commands.push(`test -f /candidate/${key}.txt || exit 10`)
      commands.push(`test "$(cat /candidate/${key}.txt)" = "${key === 'group' ? 'obsolete' : key}" || exit 10`)
      await call('commit_verifier', verifier(commands))
    } else if (req.role === 'planner-repair') {
      assert.match(req.assignment, /Published root ABI/)
      assert.doesNotMatch(req.assignment, /Published group ABI/)
      await call('commit_repair', {
        edits: [{ path: 'check.sh', oldText: '"obsolete"', newText: '"group"' }],
      })
    } else if (req.role === 'worker-leaf') {
      await run('test ! -e /partition-interface')
      await call('write_file', { path: `/work/${node.key}.txt`, content: node.key })
      await submitChild(call, node.outputs[0], `Delivered ${node.key}`)
    } else {
      assert.equal(req.role, 'worker-integrate')
      if (node.key === 'group') {
        await run([
          'test "$(cat /interface/contracts/root.txt)" = "Published root ABI"',
          'test ! -e /interface/contracts/group.txt',
          'test "$(cat /partition-interface/contracts/group.txt)" = "Published group ABI"',
          'test "$(cat /children/left/left.txt)" = left',
          'test "$(cat /children/right/right.txt)" = right',
        ].join('\n'))
        await assert.rejects(() => call('write_file', {
          path: '/partition-interface/contracts/group.txt', content: 'unexpected',
        }), /read-only file system/i)
        await call('write_file', { path: '/work/group.txt', content: 'group' })
        if (node.revision === 0) {
          const rejected = (await submitChild(call, 'group.txt', 'Group delivered')) as {
            submitted: boolean
            status: string
            passed: boolean
            exitCode: number
          }
          assert.equal(rejected.submitted, false)
          assert.equal(rejected.status, 'verifier-rejected')
          assert.equal(rejected.passed, false)
          assert.equal(rejected.exitCode, 10)
          await call('report_spec_conflict', { evidence: 'The verifier expects the obsolete group label.' })
        } else {
          await submitChild(call, 'group.txt', 'Group delivered')
        }
      } else {
        await run([
          'test ! -e /interface/contracts/root.txt',
          'test "$(cat /partition-interface/contracts/root.txt)" = "Published root ABI"',
          'test ! -e /partition-interface/contracts/group.txt',
          'cat /children/group/group.txt /children/peer/peer.txt > /work/final.txt',
        ].join('\n'))
        await call('submit', { handoffNote: 'Both root children delivered' })
      }
    }
    return { trace: null }
  }
  const engine = new SpecTreeEngine({
    store,
    runner,
    config: runConfig.parse({
      models: { planner: model, worker: model },
      budget: { requests: 64, tokens: 1_000_000, wallMs: 45_000 },
      maxDepth: 2,
      maxRevisions: 1,
    }),
    method: methodBundle.parse({}),
  })
  const result = await engine.run({
    name: 'frozen recursive interfaces',
    goal: 'Deliver the group and peer labels',
    outputs: ['final.txt'],
    inputsRef: store.putTextFiles('artifact', {}),
    rootVerifier: verifier([
      'set -e',
      'test ! -e /interface/contracts/root.txt',
      'test ! -e /partition-interface',
      'test "$(cat /candidate/final.txt)" = grouppeer',
    ]),
    rootFeedback: 'private',
  })
  assert.equal(result.verdict, 'pass', result.error ?? undefined)
  const nodes = new Map(result.nodes.map((node) => [node.key, node]))
  assert.equal(nodes.get('root')?.interfaceRef, null)
  assert.equal(nodes.get('group')?.interfaceRef, stagedRefs.get('root'))
  assert.equal(nodes.get('peer')?.interfaceRef, stagedRefs.get('root'))
  assert.equal(nodes.get('left')?.interfaceRef, stagedRefs.get('group'))
  assert.equal(nodes.get('right')?.interfaceRef, stagedRefs.get('group'))
  assert.equal(nodes.get('group')?.revision, 1)
})

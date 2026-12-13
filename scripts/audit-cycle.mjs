import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { researchSources } from '../src/provenance.ts'
import { methodBundle } from '../src/schema.ts'
import { Store } from '../src/store.ts'
import { fingerprint, rootEvidence, totalUsage } from './evidence.mjs'
import { decide } from './lib/experiment.mjs'

/**
 * Audit a completed cold-start RSI cycle directory end-to-end without trusting cached verdict summaries.
 * @param {string} directory
 */
export function auditCycle(directory) {
  const root = resolve(directory)
  const read = (/** @type {string} */ name) => JSON.parse(readFileSync(join(root, name + '.json'), 'utf8'))
  const manifest = read('manifest')
  const result = read('result')
  const proposal = read('proposal')
  const db = new DatabaseSync(join(root, 'spec-tree.sqlite'), { readOnly: true })
  const store = Object.assign(Object.create(Store.prototype), { root, db })
  try {
    assert.equal(fingerprint(manifest), result.frozen)
    const { tasks, role } = manifest
    const base = fingerprint(tasks[0].spec.method)
    const candidate = fingerprint(proposal.candidate)
    assert.equal(proposal.baseMethodRef, base)
    assert.equal(proposal.candidateRef, candidate)
    assert.deepEqual(store.readJson(candidate, methodBundle), proposal.candidate)
    const research = store.getRun(proposal.runId)
    assert.equal(research.verdict, 'completed')
    assert.equal(research.methodRef, base)
    assert.equal(research.name, 'rsi-research:' + String(role))
    const sessions = store.listSessions(research.id)
    assert.equal(sessions.length, 1)
    assert.equal(sessions[0].role, 'research')
    assert.equal(sessions[0].outcome, 'completed')
    assert.ok(sessions[0].traceRef)
    store.readBlob(sessions[0].traceRef)
    const seen = new Set([research.id])
    const inputs = new Set()
    const records = []
    function trial(/** @type {string} */ name, /** @type {any} */ task, /** @type {string} */ methodRef) {
      const { runId } = read(name)
      assert.ok(!seen.has(runId), 'Duplicate run ' + String(runId))
      seen.add(runId)
      const { run, node } = rootEvidence(store, runId)
      assert.equal(run.methodRef, methodRef)
      assert.equal(run.configRef, fingerprint(task.spec.config))
      assert.equal(node.goal, task.spec.goal)
      assert.deepEqual(node.outputs, task.spec.outputs)
      const method = store.readJson(methodRef, methodBundle)
      const runSessions = store.listSessions(runId)
      assert.ok(runSessions.length)
      for (const session of runSessions) {
        assert.ok(session.traceRef)
        store.readBlob(session.traceRef)
      }
      const targets = runSessions.filter((s) => s.role.startsWith(String(role) + '-'))
      const guidance = role === 'planner' ? method.planner.trim() : method.worker.trim()
      if (methodRef !== base && guidance) {
        assert.ok(
          targets.length && targets.every((s) => s.assignment.includes(guidance)),
          'Candidate guidance did not reach target role: ' + name,
        )
      }
      records.push({
        name,
        family: task.family,
        runId,
        verdict: run.verdict,
        receipt: node.receiptRef,
        usage: store.runUsage(runId),
        targetSessions: targets.length,
      })
      return runId
    }
    const development = trial('development', tasks[0], base)
    assert.deepEqual(researchSources(store, research.id), [development])
    const devRootId = store.getRun(development).rootNodeId
    assert.ok(devRootId)
    inputs.add(store.getNode(devRootId).inputsRef)
    function pair(/** @type {any} */ task, /** @type {string} */ left, /** @type {string} */ right) {
      const baseline = trial(left, task, base)
      const next = trial(right, task, candidate)
      const baseRootId = store.getRun(baseline).rootNodeId
      assert.ok(baseRootId)
      const input = store.getNode(baseRootId).inputsRef
      assert.ok(!inputs.has(input), 'Repeated evaluation input')
      inputs.add(input)
      return { baseline, candidate: next }
    }
    let status = 'unchanged'
    if (base !== candidate) {
      const pairs = tasks.slice(1, -1).map((/** @type {any} */ task, /** @type {number} */ i) => pair(task, 'baseline-' + String(i), 'candidate-' + String(i)))
      const decision = decide(store, development, pairs)
      assert.equal(fingerprint(decision), fingerprint(read('decision')))
      status = 'rejected'
      if (decision.promote) {
        const transfer = decide(store, development, [pair(tasks.at(-1), 'next-baseline', 'next-active')])
        assert.equal(fingerprint(transfer), fingerprint(read('transfer')))
        status = transfer.promote ? 'confirmed' : 'rolled-back'
      }
    }
    assert.equal(result.status, status)
    assert.equal(result.activeRef, status === 'confirmed' ? candidate : base)
    const runCount = /** @type {{ n: number }} */ (db.prepare('SELECT count(*) AS n FROM runs').get())
    assert.equal(runCount.n, seen.size)
    const researchUsage = store.runUsage(research.id)
    return {
      status,
      role,
      base,
      candidate,
      activeRef: result.activeRef,
      records,
      research: researchUsage,
      total: totalUsage([researchUsage, ...records.map((r) => r.usage)]),
    }
  } finally {
    db.close()
  }
}

if (import.meta.main) console.log(JSON.stringify(auditCycle(process.argv[2]), null, 2))

import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import {
  paretoFrontier,
  scoreFromRun,
  selectFrontierParent,
  selectPromotionCandidate,
} from '../src/pareto.ts'
import { researchSources } from '../src/provenance.ts'
import { methodBundle } from '../src/schema.ts'
import { Store } from '../src/store.ts'
import { fingerprint, rootEvidence, totalUsage } from './evidence.mjs'
import { decide, decisionPolicy } from './lib/experiment.mjs'

/**
 * Audit a completed cold-start RSI cycle directory (single-task or Pareto multi-task/multi-generation) end-to-end.
 * @param {string} directory
 */
export function auditCycle(directory) {
  const root = resolve(directory)
  const read = (/** @type {string} */ name) => JSON.parse(readFileSync(join(root, name + '.json'), 'utf8'))
  const manifest = read('manifest')
  const result = read('result')
  const store = Store.openReadOnly(root)
  try {
    assert.equal(fingerprint(manifest), result.frozen)
    const { tasks, role } = manifest
    const devCount = manifest.devCount ?? 1
    const generations = manifest.generations ?? 1
    const isMulti = devCount > 1 || generations > 1
    const base = fingerprint(tasks[0].spec.method)
    const seen = new Set()
    const inputs = new Set()
    const records = []
    const researchUsages = []

    const rescored = []
    if (manifest.decisionPolicy !== undefined) assert.equal(manifest.decisionPolicy, decisionPolicy)

    // An older policy vetoed any unknown token usage. Verify its evidence and
    // recorded decision independently, and expose today's result separately.
    function auditDecision(name, current, proposalId) {
      const saved = read(name)
      const { reason, ...fields } = saved
      const legacy = !manifest.decisionPolicy && !tasks[0].inputsRef
      let promote = current.promote
      if (legacy) {
        assert.ok(proposalId, 'Missing proposalId for legacy audit: ' + name)
        const row = store.db.prepare('SELECT evaluation, transfer FROM proposals WHERE researchId=?').get(proposalId)
        const recorded = JSON.parse(String(name === 'decision' ? row.evaluation : row.transfer))
        assert.deepEqual(recorded, { promote: saved.promote, reason })
        const unknown = current.evidence.some(({ baseline, candidate }) =>
          baseline.usage.unknownRequests || candidate.usage.unknownRequests)
        if (unknown && !saved.promote && reason === 'Token use is unknown for one or more requests') promote = false
        rescored.push({ name, recorded: saved.promote, current: current.promote, reason: current.reason })
      }
      const expected = { ...current, promote, activeRef: promote ? current.candidateRef : current.parentRef }
      delete expected.reason
      assert.equal(fingerprint(fields), fingerprint(expected), 'Decision evidence differs: ' + name)
      return saved
    }

    function auditResearch(
      /** @type {any} */ prop,
      /** @type {string} */ expectedParentRef,
      /** @type {readonly string[]} */ expectedSources,
    ) {
      const candidateRef = fingerprint(prop.candidate)
      assert.equal(prop.baseMethodRef, expectedParentRef)
      assert.equal(prop.candidateRef, candidateRef)
      assert.deepEqual(store.readJson(candidateRef, methodBundle), prop.candidate)
      const research = store.getRun(prop.runId)
      assert.ok(!seen.has(research.id), 'Duplicate research run ' + String(research.id))
      seen.add(research.id)
      assert.equal(research.verdict, 'completed')
      assert.equal(research.methodRef, expectedParentRef)
      assert.equal(research.configRef, fingerprint(tasks[0].spec.config))
      assert.equal(research.name, 'rsi-research:' + String(role))
      const proposal = store.db.prepare('SELECT candidateRef, summary FROM proposals WHERE researchId=?').get(research.id)
      assert.equal(proposal?.candidateRef, candidateRef)
      if (prop.summary !== undefined) assert.equal(proposal?.summary, prop.summary)
      const sessions = store.listSessions(research.id)
      assert.equal(sessions.length, 1)
      assert.equal(sessions[0].role, 'research')
      assert.equal(sessions[0].outcome, 'completed')
      assert.ok(sessions[0].traceRef)
      store.readBlob(sessions[0].traceRef)
      assert.deepEqual(researchSources(store, research.id), [...expectedSources].sort())
      researchUsages.push(store.runUsage(research.id))
      return candidateRef
    }

    function trial(
      /** @type {string} */ name,
      /** @type {any} */ task,
      /** @type {string} */ methodRef,
      /** @type {string | undefined} */ expectedInputRef,
    ) {
      const { runId } = read(name)
      assert.ok(!seen.has(runId), 'Duplicate run ' + String(runId))
      seen.add(runId)
      const { run, node } = rootEvidence(store, runId)
      assert.equal(run.methodRef, methodRef)
      assert.equal(run.configRef, fingerprint(task.spec.config))
      assert.equal(node.goal, task.spec.goal)
      assert.deepEqual(node.outputs, task.spec.outputs)
      if (task.inputsRef) {
        assert.equal(node.inputsRef, task.inputsRef)
        assert.equal(node.verifierRef, task.verifierRef)
        assert.deepEqual(node.verifier.command, task.spec.verifier.command)
        assert.equal(node.verifier.timeoutMs, task.spec.verifier.timeoutMs)
      }
      if (expectedInputRef !== undefined) assert.equal(node.inputsRef, expectedInputRef)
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
      return { runId, inputsRef: node.inputsRef }
    }

    const baseDevIds = []
    const devInputs = []
    for (let t = 0; t < devCount; t++) {
      const name = isMulti ? 'dev-base-' + String(t) : 'development'
      const { runId, inputsRef } = trial(name, tasks[t], base, undefined)
      assert.ok(!inputs.has(inputsRef), 'Repeated development input')
      inputs.add(inputsRef)
      devInputs.push(inputsRef)
      baseDevIds.push(runId)
    }

    function pair(/** @type {any} */ task, /** @type {string} */ left, /** @type {string} */ right, /** @type {string} */ candRef) {
      const baseline = trial(left, task, base, undefined)
      const next = trial(right, task, candRef, undefined)
      assert.equal(baseline.inputsRef, next.inputsRef)
      assert.ok(!inputs.has(baseline.inputsRef), 'Repeated evaluation input')
      inputs.add(baseline.inputsRef)
      return { baseline: baseline.runId, candidate: next.runId }
    }

    let status = 'unchanged'
    let candidate = base
    /** @type {ReturnType<typeof paretoFrontier> | undefined} */
    let auditedFrontier

    if (!isMulti) {
      const proposal = read('proposal')
      candidate = auditResearch(proposal, base, baseDevIds)
      if (existsSync(join(root, 'frontier.json'))) {
        const frontierDoc = read('frontier')
        const expectedScores = [scoreFromRun(store, baseDevIds[0], tasks[0].family)]
        auditedFrontier = paretoFrontier(expectedScores)
        assert.equal(fingerprint(frontierDoc.scores), fingerprint(expectedScores))
        assert.equal(fingerprint(frontierDoc.frontier), fingerprint(auditedFrontier.frontier))
        assert.equal(fingerprint(frontierDoc.dominated), fingerprint(auditedFrontier.dominated))
        assert.equal(fingerprint(frontierDoc.eliteByTask), fingerprint(auditedFrontier.eliteByTask))
      }
      if (base !== candidate) {
        const pairs = tasks
          .slice(1, -1)
          .map((/** @type {any} */ task, /** @type {number} */ i) => pair(task, 'baseline-' + String(i), 'candidate-' + String(i), candidate))
        const decision = auditDecision('decision', decide(store, baseDevIds[0], pairs), proposal.runId)
        status = 'rejected'
        if (decision.promote) {
          const transfer = auditDecision('transfer', decide(store, baseDevIds[0], [pair(tasks.at(-1), 'next-baseline', 'next-active', candidate)]), proposal.runId)
          status = transfer.promote ? 'confirmed' : 'rolled-back'
        }
      }
    } else {
      const frontierDoc = read('frontier')
      assert.equal(frontierDoc.generations.length, generations)
      const expectedScores = baseDevIds.map((id, t) => scoreFromRun(store, id, tasks[t].family))
      const evaluatedRefs = new Set([base])
      for (let g = 0; g < generations; g++) {
        const gen = frontierDoc.generations[g]
        assert.equal(gen.generation, g)
        const state = paretoFrontier(expectedScores)
        if (tasks[0].inputsRef) {
          assert.deepEqual(read('frontier-input-' + String(g)), [...state.frontier, ...state.dominated])
        }
        const expectedParent = selectFrontierParent(state.frontier, g)
        assert.equal(gen.parentRef, expectedParent.methodRef)
        const expectedSources = Object.values(expectedParent.scoresByTask).map((s) => s.runId)
        assert.deepEqual([...gen.parentRunIds].sort(), [...expectedSources].sort())
        const prop = read('proposal-' + String(g))
        assert.equal(prop.runId, gen.researchRunId)
        const candRef = auditResearch(prop, expectedParent.methodRef, expectedSources)
        assert.equal(gen.candidateRef, candRef)
        if (!evaluatedRefs.has(candRef)) {
          assert.equal(gen.skippedEvaluation, false)
          evaluatedRefs.add(candRef)
          for (let t = 0; t < devCount; t++) {
            const { runId } = trial('dev-gen-' + String(g) + '-' + String(t), tasks[t], candRef, devInputs[t])
            expectedScores.push(scoreFromRun(store, runId, tasks[t].family))
          }
        } else {
          assert.equal(gen.skippedEvaluation, true)
        }
        assert.deepEqual(gen.frontierRefs, paretoFrontier(expectedScores).frontier.map((item) => item.methodRef))
      }
      auditedFrontier = paretoFrontier(expectedScores)
      assert.equal(fingerprint(frontierDoc.scores), fingerprint(expectedScores))
      assert.equal(fingerprint(frontierDoc.frontier), fingerprint(auditedFrontier.frontier))
      assert.equal(fingerprint(frontierDoc.dominated), fingerprint(auditedFrontier.dominated))
      assert.equal(fingerprint(frontierDoc.eliteByTask), fingerprint(auditedFrontier.eliteByTask))
      const best = selectPromotionCandidate(auditedFrontier.frontier, base)
      const devArg = baseDevIds.length === 1 ? baseDevIds[0] : baseDevIds
      if (!best) {
        assert.deepEqual(read('decision'), {
          status: 'rejected',
          promote: false,
          reason: 'No non-baseline candidate survived on the development Pareto frontier',
        })
        status = 'rejected'
        candidate = base
      } else {
        candidate = best.methodRef
        const proposalId = frontierDoc.generations.find((/** @type {any} */ g) => g.candidateRef === candidate)?.researchRunId
        const pairs = tasks
          .slice(devCount, -1)
          .map((/** @type {any} */ task, /** @type {number} */ i) => pair(task, 'baseline-' + String(i), 'candidate-' + String(i), candidate))
        const decision = auditDecision('decision', decide(store, devArg, pairs), proposalId)
        status = 'rejected'
        if (decision.promote) {
          const transfer = auditDecision('transfer', decide(store, devArg, [pair(tasks.at(-1), 'next-baseline', 'next-active', candidate)]), proposalId)
          status = transfer.promote ? 'confirmed' : 'rolled-back'
        }
      }
    }

    assert.equal(result.status, status)
    assert.equal(result.activeRef, status === 'confirmed' ? candidate : base)
    if (tasks[0].inputsRef || existsSync(join(root, 'active-method.json'))) {
      assert.equal(fingerprint(read('active-method')), result.activeRef, 'Published Method differs from audited decision')
    }
    const runCount = /** @type {{ n: number }} */ (store.db.prepare('SELECT count(*) AS n FROM runs').get())
    assert.equal(runCount.n, seen.size)
    const research = totalUsage(researchUsages)
    return {
      status,
      role,
      base,
      candidate,
      activeRef: result.activeRef,
      records,
      ...(rescored.length ? { rescored } : {}),
      research,
      total: totalUsage([...researchUsages, ...records.map((r) => r.usage)]),
      ...(auditedFrontier ? { frontier: auditedFrontier } : {}),
    }
  } finally {
    store.close()
  }
}

if (import.meta.main) console.log(JSON.stringify(auditCycle(process.argv[2]), null, 2))

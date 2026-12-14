import { spawnSync } from 'node:child_process'
import { existsSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { z } from 'zod'
import { SpecTreeEngine } from '../src/engine.ts'
import { writeSftJsonl } from '../src/export.ts'
import { readVerifierFiles } from '../src/inputs.ts'
import {
  paretoCandidateSummary,
  paretoFrontier,
  scoreFromRun,
  selectFrontierParent,
  selectPromotionCandidate,
} from '../src/pareto.ts'
import { researchSources } from '../src/provenance.ts'
import { proposeMethod } from '../src/rsi.ts'
import { caseDefinition, methodBundle, runConfig, shaRef } from '../src/schema.ts'
import { configuredBackend } from '../src/sandbox-exec.ts'
import { Store } from '../src/store.ts'
import { fingerprint, rootEvidence } from './evidence.mjs'
import { decide, freezeExperiment } from './lib/experiment.mjs'

const runResult = z.object({ runId: z.uuid(), verdict: z.enum(['pass', 'fail']) })
const proposalResult = z.object({ runId: z.uuid(), candidateRef: shaRef, baseMethodRef: shaRef })

/**
 * Order a parent candidate's development run IDs with failing and higher-cost tasks first.
 * @param {import('../src/pareto.ts').ParetoCandidateSummary} parent
 */
function selectParentRunIds(parent) {
  return Object.values(parent.scoresByTask)
    .sort(
      (a, b) =>
        Number(a.passed) - Number(b.passed) ||
        (a.reward ?? Number.POSITIVE_INFINITY) - (b.reward ?? Number.POSITIVE_INFINITY) ||
        b.committedTokens - a.committedTokens ||
        b.revisions - a.revisions ||
        a.taskKey.localeCompare(b.taskKey),
    )
    .map((score) => score.runId)
}

/**
 * Run a frozen single-task or multi-task Pareto RSI cycle end-to-end.
 * @param {string} file
 * @param {string} directory
 * @param {{ runner?: import('../src/llm.ts').SessionRunner }} [opts]
 */
export async function runRsiCycle(file, directory, opts = {}) {
  const protocolFile = resolve(file)
  const dir = resolve(directory)
  const store = new Store(dir)
  const manifest = freezeExperiment(protocolFile, store)
  const frozen = fingerprint(manifest)

  function publish(name, value) {
    const path = join(dir, name + '.json')
    writeFileSync(path + '.tmp', JSON.stringify(value, null, 2) + '\n', { mode: 0o600 })
    renameSync(path + '.tmp', path)
  }

  function read(name) {
    return JSON.parse(readFileSync(join(dir, name + '.json'), 'utf8'))
  }

  async function runDirect(args) {
    const [cmd, ...rest] = args
    if (cmd === 'resume') {
      const run = store.getRun(rest[1])
      const engine = new SpecTreeEngine({
        store, runner: opts.runner, sandbox: configuredBackend(),
        config: store.readJson(run.configRef, runConfig),
        method: store.readJson(run.methodRef, methodBundle),
      })
      const { runId, verdict, usage } = await engine.resume(run.id)
      return { runId, verdict, usage }
    }
    if (cmd === 'run') {
      const spec = caseDefinition.parse(JSON.parse(readFileSync(rest[0], 'utf8')))
      const inputsRef = store.captureEntireDirectory(spec.inputsDir, spec.config.maxArtifactBytes, 'artifact')
      const verifierFiles = readVerifierFiles(spec.verifier.dir, store, spec.config.maxArtifactBytes)
      const engine = new SpecTreeEngine({
        store,
        runner: opts.runner,
        sandbox: configuredBackend(),
        config: spec.config,
        method: spec.method,
      })
      const res = await engine.run({
        name: `${spec.name}:spec-tree`,
        goal: spec.goal,
        outputs: spec.outputs,
        inputsRef,
        rootFeedback: spec.feedback,
        rootVerifier: { command: spec.verifier.command, files: verifierFiles, timeoutMs: spec.verifier.timeoutMs },
      })
      return {
        storeDir: dir,
        runId: res.runId,
        verdict: res.verdict,
        ...(res.rootReceipt?.reward !== undefined ? { reward: res.rootReceipt.reward } : {}),
        usage: res.usage,
      }
    }
    if (cmd === 'rsi-propose') {
      const frontierIdx = rest.indexOf('--frontier')
      const frontierFile = frontierIdx >= 0 ? rest[frontierIdx + 1] : undefined
      const pos = frontierIdx >= 0 ? rest.filter((_, i) => i !== frontierIdx && i !== frontierIdx + 1) : rest
      const [, devRunId, targetRole, ...extra] = pos
      const run = store.getRun(devRunId)
      const config = store.readJson(run.configRef, runConfig)
      const baseMethod = store.readJson(run.methodRef, methodBundle)
      const frontier = frontierFile
        ? z.array(paretoCandidateSummary).parse(JSON.parse(readFileSync(frontierFile, 'utf8')))
        : undefined
      const proposed = await proposeMethod({
        store,
        runner: opts.runner,
        config,
        baseMethod,
        runIds: [devRunId, ...extra],
        targetRole: /** @type {'planner' | 'worker'} */ (targetRole),
        ...(frontier ? { frontier } : {}),
      })
      return {
        ...proposed,
        baseMethodRef: run.methodRef,
        candidateRef: store.putJson(proposed.candidate),
        usage: store.runUsage(proposed.runId),
      }
    }
    throw new Error('Unsupported direct command: ' + String(cmd))
  }

  function reconcile(name, args, validateRun) {
    const marker = join(dir, name + '.started.json')
    if (!existsSync(marker)) {
      const row = store.db.prepare('SELECT coalesce(max(rowid),0) AS cursor FROM runs').get()
      writeFileSync(marker, JSON.stringify({ args, cursor: row.cursor, started: Date.now() }), {
        mode: 0o600, flag: 'wx',
      })
      return { args }
    }
    const mark = read(name + '.started')
    if (fingerprint(mark.args) !== fingerprint(args) || !Number.isInteger(mark.cursor)) {
      throw new Error('Cannot identify unfinished stage: ' + name)
    }
    const rows = store.db.prepare('SELECT id FROM runs WHERE rowid > ?').all(mark.cursor)
    if (rows.length !== 1) throw new Error('Ambiguous unfinished stage: ' + name)
    const runId = String(rows[0].id)
    const run = store.getRun(runId)
    const usage = store.runUsage(runId)
    if (args[0] === 'run') {
      validateRun(run)
      if (run.verdict === 'error' || run.verdict === 'running') return { args: ['resume', dir, runId] }
      return { value: { runId, verdict: run.verdict, usage } }
    }
    const proposal = store.db.prepare('SELECT candidateRef, summary FROM proposals WHERE researchId=?').get(runId)
    if (run.verdict !== 'completed' || !proposal) throw new Error('No committed proposal for ' + name)
    const candidate = store.readJson(String(proposal.candidateRef), methodBundle)
    return { value: { runId, ...proposal, candidate, baseMethodRef: run.methodRef, usage } }
  }

  async function stage(name, originalArgs, schema, validateRun) {
    if (fingerprint(freezeExperiment(protocolFile, store)) !== frozen) {
      throw new Error('Experiment changed during execution')
    }
    if (existsSync(join(dir, name + '.json'))) return schema.parse(read(name))
    const { args, value: recovered } = reconcile(name, originalArgs, validateRun)
    let value = recovered
    if (args && opts.runner) {
      value = await runDirect(args)
      writeFileSync(join(dir, name + '.stderr'), '')
    } else if (args) {
      const result = spawnSync(process.execPath, ['src/cli.ts', ...args], {
        encoding: 'utf8',
        maxBuffer: 16 * 1024 * 1024,
      })
      writeFileSync(join(dir, name + '.stderr'), result.stderr)
      if (result.error) throw result.error
      if (!result.stdout) throw new Error(name + ' failed, inspect its stderr and run store')
      value = JSON.parse(result.stdout)
      if (result.status !== 0 && !(result.status === 1 && runResult.safeParse(value).data?.verdict === 'fail')) {
        publish(name + '.error', value)
        throw new Error(name + ' execution failed')
      }
    }
    if (value?.verdict === 'error') {
      publish(name + '.error', value)
      throw new Error(name + ' execution failed: ' + String(store.getRun(value.runId).error))
    }
    if (fingerprint(freezeExperiment(protocolFile, store)) !== frozen) throw new Error('Experiment changed during execution')
    const parsed = schema.parse(value)
    publish(name, value)
    return parsed
  }

  async function trial(index, name, ref) {
    const method = store.readJson(ref, methodBundle)
    if (fingerprint(method) !== ref) throw new Error('Method digest mismatch')
    const task = manifest.tasks[index]
    const { spec } = task
    publish(name + '.case', { ...spec, method })
    function validateRun(run) {
      const node = run.rootNodeId && store.getNode(run.rootNodeId)
      if (!node || run.methodRef !== ref || run.configRef !== fingerprint(spec.config) ||
          node.feedback !== 'private' || node.verifierOrigin !== 'root-oracle' ||
          node.inputsRef !== task.inputsRef || node.verifierRef !== task.verifierRef ||
          node.goal !== spec.goal || fingerprint(node.outputs) !== fingerprint(spec.outputs) ||
          node.verifier.timeoutMs !== spec.verifier.timeoutMs ||
          fingerprint(node.verifier.command) !== fingerprint(spec.verifier.command)) {
        throw new Error('Run snapshot mismatch: ' + name)
      }
    }
    const result = await stage(name, ['run', join(dir, name + '.case.json'), '--out', dir], runResult, validateRun)
    const { run } = rootEvidence(store, result.runId)
    validateRun(run)
    if (run.verdict !== result.verdict) throw new Error('Verdict mismatch: ' + name)
    if (index < manifest.devCount) {
      writeSftJsonl(store, [run.id], join(dir, name + '.sft.jsonl'), { eligibleOnly: true })
    }
    return run.id
  }

  async function evaluateGate(base, candidateRef, proposalRunId, baseDevRunIds, devCount) {
    const pairs = []
    for (let i = 0; i < manifest.tasks.length - devCount - 1; i++) {
      const idx = devCount + i
      const baseline = () => trial(idx, 'baseline-' + String(i), base)
      const candidate = () => trial(idx, 'candidate-' + String(i), candidateRef)
      pairs.push(
        i % 2
          ? { candidate: await candidate(), baseline: await baseline() }
          : { baseline: await baseline(), candidate: await candidate() },
      )
    }
    const devArg = baseDevRunIds.length === 1 ? baseDevRunIds[0] : baseDevRunIds
    const decision = decide(store, devArg, pairs)
    store.db
      .prepare('UPDATE proposals SET evaluation=? WHERE researchId=? AND candidateRef=?')
      .run(JSON.stringify({ promote: decision.promote, reason: decision.reason }), proposalRunId, candidateRef)
    publish('decision', decision)
    if (!decision.promote) return { status: 'rejected', activeRef: base }
    const active = z.object({ activeRef: shaRef }).parse(read('decision'))
    const next = manifest.tasks.length - 1
    const baseline = await trial(next, 'next-baseline', base)
    const candidate = await trial(next, 'next-active', active.activeRef)
    const transfer = decide(store, devArg, [{ baseline, candidate }])
    store.db
      .prepare('UPDATE proposals SET transfer=? WHERE researchId=? AND candidateRef=?')
      .run(JSON.stringify({ promote: transfer.promote, reason: transfer.reason }), proposalRunId, candidateRef)
    publish('transfer', transfer)
    return { status: transfer.promote ? 'confirmed' : 'rolled-back', activeRef: transfer.activeRef }
  }

  async function cycle() {
    if (existsSync(join(dir, 'manifest.json'))) {
      if (fingerprint(read('manifest')) !== frozen) throw new Error('Frozen manifest mismatch')
    } else {
      publish('manifest', manifest)
    }
    const devCount = manifest.devCount
    const generations = manifest.generations
    const isMulti = devCount > 1 || generations > 1
    const base = store.putJson(manifest.tasks[0].spec.method)

    const baseDevRunIds = []
    const allScores = []
    for (let t = 0; t < devCount; t++) {
      const name = isMulti ? 'dev-base-' + String(t) : 'development'
      const runId = await trial(t, name, base)
      baseDevRunIds.push(runId)
      allScores.push(scoreFromRun(store, runId, manifest.tasks[t].family))
    }

    let frontierState = paretoFrontier(allScores)
    const evaluatedRefs = new Set([base])
    const proposalByCandidate = new Map()
    const generationHistory = []
    let lastProposal = null

    for (let g = 0; g < generations; g++) {
      const parent = selectFrontierParent(frontierState.frontier, g)
      const parentRunIds = selectParentRunIds(parent)
      const propName = isMulti ? 'proposal-' + String(g) : 'proposal'
      let propArgs
      if (isMulti) {
        const input = 'frontier-input-' + String(g)
        const frontierInputPath = join(dir, input + '.json')
        const comparisons = [...frontierState.frontier, ...frontierState.dominated]
        if (existsSync(frontierInputPath)) {
          if (fingerprint(read(input)) !== fingerprint(comparisons)) throw new Error('Frontier input mismatch: ' + input)
        } else {
          publish(input, comparisons)
        }
        propArgs = [
          'rsi-propose',
          dir,
          parentRunIds[0],
          manifest.role,
          ...parentRunIds.slice(1),
          '--frontier',
          frontierInputPath,
        ]
      } else {
        propArgs = ['rsi-propose', dir, parentRunIds[0], manifest.role]
      }
      const proposed = await stage(propName, propArgs, proposalResult)
      const recorded = store.db
        .prepare('SELECT candidateRef FROM proposals WHERE researchId=?')
        .get(proposed.runId)
      const expectedSources = [...parentRunIds].sort()
      const actualSources = researchSources(store, proposed.runId)
      const research = store.getRun(proposed.runId)
      if (
        recorded?.candidateRef !== proposed.candidateRef ||
        proposed.baseMethodRef !== parent.methodRef ||
        research.verdict !== 'completed' || research.methodRef !== parent.methodRef ||
        research.name !== 'rsi-research:' + manifest.role ||
        research.configRef !== fingerprint(manifest.tasks[0].spec.config) ||
        fingerprint(actualSources) !== fingerprint(expectedSources)
      ) {
        throw new Error('Proposal provenance mismatch')
      }
      lastProposal = proposed
      if (!proposalByCandidate.has(proposed.candidateRef)) {
        proposalByCandidate.set(proposed.candidateRef, proposed.runId)
      }
      const alreadyEvaluated = evaluatedRefs.has(proposed.candidateRef)
      if (!alreadyEvaluated && isMulti) {
        evaluatedRefs.add(proposed.candidateRef)
        for (let t = 0; t < devCount; t++) {
          const runId = await trial(t, 'dev-gen-' + String(g) + '-' + String(t), proposed.candidateRef)
          allScores.push(scoreFromRun(store, runId, manifest.tasks[t].family))
        }
        frontierState = paretoFrontier(allScores)
      }
      generationHistory.push({
        generation: g,
        parentRef: parent.methodRef,
        parentRunIds,
        researchRunId: proposed.runId,
        candidateRef: proposed.candidateRef,
        skippedEvaluation: alreadyEvaluated || !isMulti,
        frontierRefs: frontierState.frontier.map((item) => item.methodRef),
      })
      publish('frontier', { generations: generationHistory, scores: allScores, ...frontierState })
    }

    if (!isMulti) {
      if (!lastProposal || lastProposal.candidateRef === base) return { status: 'unchanged', activeRef: base }
      return evaluateGate(base, lastProposal.candidateRef, lastProposal.runId, baseDevRunIds, devCount)
    }

    const best = selectPromotionCandidate(frontierState.frontier, base)
    if (!best) {
      const decision = {
        status: 'rejected',
        promote: false,
        reason: 'No non-baseline candidate survived on the development Pareto frontier',
      }
      publish('decision', decision)
      return { status: 'rejected', activeRef: base }
    }
    const propRunId = proposalByCandidate.get(best.methodRef)
    if (!propRunId) throw new Error('Missing proposal run for frontier candidate ' + best.methodRef)
    return evaluateGate(base, best.methodRef, propRunId, baseDevRunIds, devCount)
  }

  try {
    const outcome = await cycle()
    const activeMethod = store.readJson(outcome.activeRef, methodBundle)
    if (fingerprint(activeMethod) !== outcome.activeRef) throw new Error('Corrupt active Method')
    publish('active-method', activeMethod)
    publish('result', { ...outcome, frozen })
    return outcome
  } finally {
    store.close()
  }
}

if (import.meta.main) {
  const [file, directory] = process.argv.slice(2)
  if (!file || !directory) throw new Error('Usage: node scripts/rsi-cycle.mjs <protocol.json> <store>')
  const outcome = await runRsiCycle(file, directory)
  console.log(JSON.stringify(outcome))
}

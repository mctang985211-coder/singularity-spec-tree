import { createHash } from 'node:crypto'
import { lstatSync, readdirSync, readFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { z } from 'zod'
import { comparePairedMethodRuns } from '../../src/rsi.ts'
import { caseDefinition, methodBundle } from '../../src/schema.ts'
import { fingerprint } from '../evidence.mjs'

const taskSchema = z.strictObject({
  family: z.string().trim().min(1),
  file: z.string().min(1),
})

const protocolSchema = z.strictObject({
  role: z.enum(['planner', 'worker']),
  development: taskSchema,
  heldOut: z.array(taskSchema).min(2),
  followUp: taskSchema,
})

/** @param {string} path @returns {unknown} */
function hashTree(path) {
  const stat = lstatSync(path)
  if (stat.isDirectory()) {
    return readdirSync(path)
      .sort()
      .map((name) => [name, hashTree(join(path, name))])
  }
  if (!stat.isFile()) throw new Error('Unsupported experiment file: ' + path)
  return [stat.mode, createHash('sha256').update(readFileSync(path)).digest('hex')]
}

/**
 * Freeze all tasks, inputs, root oracles, configs, baseline Method, and source revisions for an RSI cycle.
 * @param {string} file
 */
export function freezeExperiment(file) {
  const plan = protocolSchema.parse(JSON.parse(readFileSync(file, 'utf8')))
  const families = new Set()
  const inputs = new Set()
  const tasks = [plan.development, ...plan.heldOut, plan.followUp].map(({ family, file: relative }) => {
    const path = resolve(dirname(file), relative)
    const spec = caseDefinition.parse(JSON.parse(readFileSync(path, 'utf8')))
    if (spec.feedback !== 'private' || spec.config.readonly.length || spec.config.network) {
      throw new Error('Frozen experiments require private feedback and self-contained offline tasks')
    }
    spec.inputsDir = resolve(dirname(path), spec.inputsDir)
    spec.verifier.dir = resolve(dirname(path), spec.verifier.dir)
    const input = fingerprint(hashTree(spec.inputsDir))
    if (families.has(family) || inputs.has(input)) {
      throw new Error('Repeated family or input: ' + family)
    }
    families.add(family)
    inputs.add(input)
    return { family, spec, input, oracle: fingerprint(hashTree(spec.verifier.dir)) }
  })
  const base = tasks[0].spec
  for (const { spec } of tasks) {
    if (fingerprint(spec.method) !== fingerprint(base.method) || fingerprint(spec.config) !== fingerprint(base.config)) {
      throw new Error('All tasks must share the baseline Method, models and budgets')
    }
  }
  const source = fingerprint(['src', 'cordis.patch.yml', 'package.json', 'pnpm-lock.yaml', 'patches'].map(hashTree))
  return {
    role: plan.role,
    tasks,
    source,
    endpoint: process.env.SINGULARITY_SPIKE_BASE_URL ?? null,
  }
}

/**
 * Evaluate paired held-out or transfer runs strictly against a frozen baseline development run.
 * @param {import('../../src/store.ts').Store} store
 * @param {string} development
 * @param {readonly { baseline: string; candidate: string }[]} pairs
 */
export function decide(store, development, pairs) {
  const dev = store.getRun(development)
  if (!dev.rootNodeId) throw new Error('Missing development root')
  const root = store.getNode(dev.rootNodeId)
  const evaluation = comparePairedMethodRuns(
    pairs.map(({ baseline, candidate }) => ({
      baseline: { store, runId: baseline },
      candidate: { store, runId: candidate },
    })),
  )
  const evaluated = new Set()
  for (const pair of evaluation.evidence) {
    if (evaluated.has(pair.inputRef)) throw new Error('Repeated held-out input')
    evaluated.add(pair.inputRef)
    if (pair.inputRef === root.inputsRef || pair.baseline.methodRef !== dev.methodRef) {
      throw new Error('Development overlap or baseline drift')
    }
  }
  const candidateRef = evaluation.evidence[0].candidate.methodRef
  const activeRef = evaluation.promote ? candidateRef : dev.methodRef
  const method = store.readJson(activeRef, methodBundle)
  if (fingerprint(method) !== activeRef) throw new Error('Corrupt active Method')
  return { ...evaluation, development, parentRef: dev.methodRef, candidateRef, activeRef }
}

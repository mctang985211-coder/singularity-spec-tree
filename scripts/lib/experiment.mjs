import { readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { z } from 'zod'
import { readVerifierFiles } from '../../src/inputs.ts'
import { comparePairedMethodRuns } from '../../src/rsi.ts'
import { caseDefinition, methodBundle } from '../../src/schema.ts'
import { storeVerifierFiles } from '../../src/verifier.ts'
import { executionBackend, fingerprint, hashTree } from '../evidence.mjs'

export const decisionPolicy = 'conservative-paired-v2'

const taskSchema = z.strictObject({
  family: z.string().trim().min(1),
  file: z.string().min(1),
})

const protocolSchema = z.strictObject({
  role: z.enum(['planner', 'worker']),
  development: z.union([taskSchema, z.array(taskSchema).min(1)]),
  heldOut: z.array(taskSchema).min(2),
  followUp: taskSchema,
  generations: z.number().int().positive().optional(),
  method: z.string().min(1).optional(),
})

/**
 * Freeze all tasks, inputs, root oracles, configs, baseline Method, and source revisions for an RSI cycle.
 * @param {string} file
 * @param {import('../../src/store.ts').Store} [store]
 */
export function freezeExperiment(file, store) {
  const plan = protocolSchema.parse(JSON.parse(readFileSync(file, 'utf8')))
  const seed = plan.method && methodBundle.parse(JSON.parse(readFileSync(resolve(dirname(file), plan.method), 'utf8')))
  const devTasks = Array.isArray(plan.development) ? plan.development : [plan.development]
  const families = new Set()
  const inputs = new Set()
  const tasks = [...devTasks, ...plan.heldOut, plan.followUp].map(({ family, file: relative }) => {
    const path = resolve(dirname(file), relative)
    const spec = caseDefinition.parse(JSON.parse(readFileSync(path, 'utf8')))
    if (seed) {
      if (spec.method.planner || spec.method.worker || Object.keys(spec.method.workerFiles).length) {
        throw new Error('Declare the shared Method only in the protocol')
      }
      spec.method = seed
    }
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
    const task = { family, spec, input, oracle: fingerprint(hashTree(spec.verifier.dir)) }
    if (!store) return task
    const inputsRef = store.captureEntireDirectory(spec.inputsDir, spec.config.maxArtifactBytes)
    const files = readVerifierFiles(spec.verifier.dir, store, spec.config.maxArtifactBytes)
    const verifierRef = storeVerifierFiles(store, { ...spec.verifier, files })
    return { ...task, inputsRef, verifierRef }
  })
  const base = tasks[0].spec
  if (plan.role === 'planner' && !base.config.maxDepth) throw new Error('Planner research requires maxDepth > 0')
  for (const { spec } of tasks) {
    if (fingerprint(spec.method) !== fingerprint(base.method) || fingerprint(spec.config) !== fingerprint(base.config)) {
      throw new Error('All tasks must share the baseline Method, models and budgets')
    }
  }
  const source = fingerprint([
    'src', 'cordis.patch.yml', 'package.json', 'pnpm-lock.yaml', 'patches',
    'scripts/rsi-cycle.mjs', 'scripts/lib/experiment.mjs', 'scripts/evidence.mjs',
  ].map(hashTree))
  return {
    decisionPolicy,
    role: plan.role,
    devCount: devTasks.length,
    generations: plan.generations ?? 1,
    tasks,
    source,
    backend: executionBackend(),
    endpoint: process.env.SINGULARITY_SPIKE_BASE_URL ?? null,
  }
}

/**
 * Evaluate paired held-out or transfer runs strictly against frozen baseline development run(s).
 * @param {import('../../src/store.ts').Store} store
 * @param {string | readonly string[]} development
 * @param {readonly { baseline: string; candidate: string }[]} pairs
 */
export function decide(store, development, pairs) {
  const devIds = Array.isArray(development) ? development : [development]
  if (!devIds.length) throw new Error('Missing development run')
  const devInputs = new Set()
  let baseMethodRef = ''
  for (const id of devIds) {
    const dev = store.getRun(id)
    if (!dev.rootNodeId) throw new Error('Missing development root')
    if (!baseMethodRef) baseMethodRef = dev.methodRef
    else if (dev.methodRef !== baseMethodRef) throw new Error('Development baseline Method mismatch')
    devInputs.add(store.getNode(dev.rootNodeId).inputsRef)
  }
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
    if (devInputs.has(pair.inputRef) || pair.baseline.methodRef !== baseMethodRef) {
      throw new Error('Development overlap or baseline drift')
    }
  }
  const candidateRef = evaluation.evidence[0].candidate.methodRef
  const activeRef = evaluation.promote ? candidateRef : baseMethodRef
  const method = store.readJson(activeRef, methodBundle)
  if (fingerprint(method) !== activeRef) throw new Error('Corrupt active Method')
  return { ...evaluation, development, parentRef: baseMethodRef, candidateRef, activeRef }
}

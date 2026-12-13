import { createHash } from 'node:crypto'
import { execFileSync, spawnSync } from 'node:child_process'
import { existsSync, lstatSync, mkdirSync, readdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { z } from 'zod'
import { Store } from '../src/store.ts'
import { artifactManifest, budgetSpec, caseDefinition, methodBundle, modelSpec, mountSpec } from '../src/schema.ts'
import { storeVerifierFiles } from '../src/verifier.ts'
import { failureKind, fingerprint, totalUsage } from './evidence.mjs'

const protocol = z.strictObject({
  rounds: z.int().positive(),
  method: z.string().min(1),
  profile: z.string().min(1).optional(),
  batchBudget: budgetSpec.optional(),
  readonly: z.array(mountSpec).default([]),
  tasks: z.array(z.strictObject({ family: z.string().trim().min(1), file: z.string().min(1) })).min(1),
})

/** @param {string} source */
function mountFingerprint(source) {
  const stat = lstatSync(source)
  if (stat.isFile()) {
    return fingerprint({ kind: 'file', sha256: createHash('sha256').update(readFileSync(source)).digest('hex') })
  }
  if (!stat.isDirectory()) throw new Error('Unsupported readonly mount: ' + source)
  const gitHead = existsSync(join(source, '.git'))
    ? execFileSync('git', ['-C', source, 'rev-parse', 'HEAD'], { encoding: 'utf8' }).trim()
    : null
  const entries = readdirSync(source).sort()
  return fingerprint({
    kind: 'dir',
    dev: stat.dev,
    mode: stat.mode,
    ...(entries.length <= 200 ? { entries } : {}),
    ...(gitHead ? { gitHead } : {}),
  })
}

const profileSchema = z.strictObject({ model: modelSpec })

/** @param {string} path */
const readJson = (path) => /** @type {Record<string, unknown>} */ (JSON.parse(readFileSync(path, 'utf8')))

/**
 * Alternate Spec-Tree vs leaf-only order symmetrically across rounds and families.
 * @param {readonly { family: string }[]} tasks
 * @param {number} rounds
 * @returns {{ round: number; family: string; mode: 'spec-tree' | 'leaf-only'; index: number }[]}
 */
export function schedule(tasks, rounds) {
  /** @type {{ round: number; family: string; mode: 'spec-tree' | 'leaf-only'; index: number }[]} */
  const plan = []
  for (let round = 1; round <= rounds; round++) {
    for (const [index, { family }] of tasks.entries()) {
      /** @type {('spec-tree' | 'leaf-only')[]} */
      const modes = ['spec-tree', 'leaf-only']
      if ((round + index) % 2 === 0) modes.reverse()
      for (const mode of modes) plan.push({ round, family, mode, index })
    }
  }
  return plan
}

/**
 * Freeze all benchmark tasks, shared Method, budgets, inputs, root oracles, and source code into CAS.
 * @param {string} file
 * @param {Store} store
 * @param {string | undefined} [endpoint]
 */
export function freeze(file, store, endpoint = process.env.SINGULARITY_SPIKE_BASE_URL) {
  const { tasks, rounds, method, profile, batchBudget, readonly } = protocol.parse(readJson(file))
  const guidance = methodBundle.parse(readJson(resolve(dirname(file), method)))
  const plan = schedule(tasks, rounds)
  const armBudget = batchBudget
    ? budgetSpec.parse({
        requests: Math.floor(batchBudget.requests / plan.length),
        tokens: Math.floor(batchBudget.tokens / plan.length),
        wallMs: batchBudget.wallMs,
      })
    : undefined
  const frozen = tasks.map(({ family, file: relative }) => {
    const path = resolve(dirname(file), relative)
    const raw = readJson(path)
    const cfg = /** @type {Record<string, unknown>} */ (raw.config)
    if (armBudget) cfg.budget = armBudget
    if (profile) {
      const { model } = profileSchema.parse(readJson(resolve(dirname(file), profile)))
      cfg.models = { planner: model, worker: model }
    }
    const spec = caseDefinition.parse(raw)
    const config = spec.config
    const unapproved = config.readonly.some(
      (mount) => !readonly.some((allowed) => allowed.source === mount.source && allowed.target === mount.target),
    )
    if (config.network || unapproved || !config.maxDepth || spec.feedback !== 'private') {
      throw new Error('Require offline private tasks with positive depth: ' + family)
    }
    if (spec.method.planner || spec.method.worker || Object.keys(spec.method.workerFiles).length) {
      throw new Error('Declare the shared Method only in the protocol')
    }
    spec.method = guidance
    spec.inputsDir = resolve(dirname(path), spec.inputsDir)
    spec.verifier.dir = resolve(dirname(path), spec.verifier.dir)
    const inputsRef = store.captureEntireDirectory(spec.inputsDir, config.maxArtifactBytes, 'artifact')
    const oracle = store.captureEntireDirectory(spec.verifier.dir, config.maxArtifactBytes, 'verifier')
    const files = Object.fromEntries(
      store
        .readJson(oracle, artifactManifest)
        .files.map(({ path: p, blob }) => [p, store.readBlob(blob).toString('utf8')]),
    )
    const verifierRef = storeVerifierFiles(store, { files })
    return { family, spec, inputsRef, verifierRef }
  })
  for (const key of /** @type {const} */ (['family', 'inputsRef'])) {
    if (new Set(frozen.map((task) => task[key])).size !== tasks.length) throw new Error('Duplicate ' + key)
  }
  const sources = ['src', 'patches'].map((dir) => store.captureEntireDirectory(dir, 10_000_000, 'artifact'))
  for (const path of ['package.json', 'pnpm-lock.yaml', 'cordis.patch.yml', import.meta.filename]) {
    sources.push(store.putBlob(readFileSync(path)))
  }
  return {
    tasks: frozen,
    plan,
    sources,
    readonly: readonly.map((mount) => ({ ...mount, digest: mountFingerprint(mount.source) })),
    node: process.version,
    ...(batchBudget ? { batchBudget } : {}),
    revision: execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim(),
    endpointHash: fingerprint(z.string().min(1).parse(endpoint)),
  }
}

/**
 * Atomically write a 0600 JSON file inside the paired experiment directory.
 * @param {string} dir
 * @param {string} name
 * @param {unknown} value
 */
export function publish(dir, name, value) {
  const path = join(dir, name + '.json')
  writeFileSync(path + '.tmp', JSON.stringify(value, null, 2) + '\n', { mode: 0o600 })
  renameSync(path + '.tmp', path)
}

/** @param {string} file @param {string} dir */
function runPaired(file, dir) {
  mkdirSync(dirname(dir), { recursive: true })
  mkdirSync(dir, { mode: 0o700 })
  const store = new Store(dir)
  /** @type {{ round: number; family: string; mode: string; index: number; args: string[]; runId: string; verdict: string; usage: ReturnType<Store['runUsage']>; failure?: string }[]} */
  const arms = []
  try {
    const manifest = freeze(file, store)
    const ref = store.putJson(manifest)
    publish(dir, 'manifest', manifest)
    const check = () => {
      if (fingerprint(freeze(file, store)) !== ref) throw new Error('Experiment drift')
    }
    for (const arm of manifest.plan) {
      check()
      const taskPath = join(dir, 'task-' + String(arm.index) + '.json')
      publish(dir, 'task-' + String(arm.index), manifest.tasks[arm.index].spec)
      const args = ['src/cli.ts', 'run', taskPath, '--mode', arm.mode, '--out', dir]
      publish(dir, 'status', { ref, arms, running: arm, args })
      const result = spawnSync(process.execPath, args, { encoding: 'utf8', maxBuffer: 16_000_000 })
      if (result.error) throw result.error
      writeFileSync(join(dir, String(arms.length) + '.stderr'), result.stderr)
      writeFileSync(join(dir, String(arms.length) + '.stdout'), result.stdout)
      const parsed = /** @type {{ runId: string; verdict: string }} */ (
        JSON.parse(readFileSync(join(dir, String(arms.length) + '.stdout'), 'utf8'))
      )
      const run = store.getRun(parsed.runId)
      const requests = /** @type {{ status: number | null; error: string | null }[]} */ (
        store.db.prepare('SELECT status, error FROM requests WHERE runId=?').all(parsed.runId)
      )
      const kind =
        run.verdict === 'error' && parsed.verdict === 'error' && result.status === 1
          ? failureKind(run.error, requests)
          : null
      const recoverable = kind === 'budget' || kind === 'execution-error' || kind === 'verifier-error'
      arms.push({
        ...arm,
        args,
        runId: parsed.runId,
        verdict: parsed.verdict,
        usage: store.runUsage(parsed.runId),
        ...(kind ? { failure: kind } : {}),
      })
      publish(dir, 'status', { ref, arms, complete: false })
      check()
      if (recoverable) continue
      if (
        run.verdict !== parsed.verdict ||
        !['pass', 'fail'].includes(parsed.verdict) ||
        result.status !== (parsed.verdict === 'pass' ? 0 : 1) ||
        !run.rootNodeId ||
        !store.getNode(run.rootNodeId).receiptRef
      ) {
        throw new Error('Incomplete arm ' + parsed.runId + ': ' + String(run.error))
      }
    }
    const complete = arms.every((arm) => !arm.failure)
    publish(dir, 'status', { ref, arms, complete })
    if (!complete) throw new Error('One or more arms did not reach a terminal root verdict. Inspect status.json')
    console.log(JSON.stringify({ ref, arms: arms.length, usage: totalUsage(arms.map((a) => a.usage)) }))
  } finally {
    store.close()
  }
}

if (import.meta.main) {
  const [file, dir] = process.argv.slice(2)
  if (!file || !dir) throw new Error('Usage: node scripts/paired.mjs protocol.json new-directory')
  runPaired(resolve(file), resolve(dir))
}

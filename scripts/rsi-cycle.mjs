import { spawnSync } from 'node:child_process'
import { existsSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { z } from 'zod'
import { writeSftJsonl } from '../src/export.ts'
import { methodBundle, shaRef } from '../src/schema.ts'
import { Store } from '../src/store.ts'
import { fingerprint } from './evidence.mjs'
import { decide, freezeExperiment } from './lib/experiment.mjs'

const [file, directory] = process.argv.slice(2)
if (!file || !directory) throw new Error('Usage: node scripts/rsi-cycle.mjs <protocol.json> <store>')
const dir = resolve(directory)
const store = new Store(dir)
const runResult = z.object({ runId: z.uuid(), verdict: z.enum(['pass', 'fail']) })
const proposal = z.object({ runId: z.uuid(), candidateRef: shaRef, baseMethodRef: shaRef })
const manifest = freezeExperiment(resolve(file))
const frozen = fingerprint(manifest)

function publish(name, value) {
  const path = join(dir, name + '.json')
  writeFileSync(path + '.tmp', JSON.stringify(value, null, 2) + '\n', { mode: 0o600 })
  renameSync(path + '.tmp', path)
}

function read(name) {
  return JSON.parse(readFileSync(join(dir, name + '.json'), 'utf8'))
}

function stage(name, args, schema) {
  if (fingerprint(freezeExperiment(resolve(file))) !== frozen) {
    throw new Error('Experiment changed during execution')
  }
  if (existsSync(join(dir, name + '.json'))) return schema.parse(read(name))
  const mark = name + '.started'
  if (existsSync(join(dir, mark + '.json'))) throw new Error('Inspect unfinished stage before retry: ' + name)
  publish(mark, { args, started: Date.now() })
  const result = spawnSync(process.execPath, ['src/cli.ts', ...args], {
    encoding: 'utf8',
    maxBuffer: 16 * 1024 * 1024,
  })
  writeFileSync(join(dir, name + '.stderr'), result.stderr)
  if (result.error) throw result.error
  if (!result.stdout) throw new Error(name + ' failed, inspect its stderr and run store')
  const value = JSON.parse(result.stdout)
  if (result.status !== 0 && !(result.status === 1 && runResult.safeParse(value).data?.verdict === 'fail')) {
    publish(name + '.error', value)
    throw new Error(name + ' execution failed')
  }
  const parsed = schema.parse(value)
  publish(name, value)
  return parsed
}

function trial(index, name, ref) {
  const method = store.readJson(ref, methodBundle)
  if (fingerprint(method) !== ref) throw new Error('Method digest mismatch')
  const spec = manifest.tasks[index].spec
  publish(name + '.case', { ...spec, method })
  const result = stage(name, ['run', join(dir, name + '.case.json'), '--out', dir], runResult)
  const run = store.getRun(result.runId)
  if (run.methodRef !== ref || run.configRef !== fingerprint(spec.config) || run.verdict !== result.verdict) {
    throw new Error('Run snapshot mismatch: ' + name)
  }
  writeSftJsonl(store, [run.id], join(dir, name + '.sft.jsonl'), { eligibleOnly: true })
  return run.id
}

function cycle() {
  if (existsSync(join(dir, 'manifest.json'))) {
    if (fingerprint(read('manifest')) !== frozen) throw new Error('Frozen manifest mismatch')
  } else {
    publish('manifest', manifest)
  }
  const base = store.putJson(manifest.tasks[0].spec.method)
  const development = trial(0, 'development', base)
  const proposed = stage('proposal', ['rsi-propose', dir, development, manifest.role], proposal)
  const recorded = store.db
    .prepare(
      `
    SELECT candidateRef FROM proposals JOIN research_sources USING(researchId)
    WHERE researchId=? AND developmentId=?
  `,
    )
    .get(proposed.runId, development)
  if (
    recorded?.candidateRef !== proposed.candidateRef ||
    proposed.baseMethodRef !== base ||
    store.getRun(proposed.runId).verdict !== 'completed'
  ) {
    throw new Error('Proposal provenance mismatch')
  }
  if (proposed.candidateRef === base) return { status: 'unchanged', activeRef: base }
  const pairs = manifest.tasks.slice(1, -1).map((_, i) => {
    const baseline = () => trial(i + 1, 'baseline-' + String(i), base)
    const candidate = () => trial(i + 1, 'candidate-' + String(i), proposed.candidateRef)
    return i % 2 ? { candidate: candidate(), baseline: baseline() } : { baseline: baseline(), candidate: candidate() }
  })
  const decision = decide(store, development, pairs)
  store.db
    .prepare('UPDATE proposals SET evaluation=? WHERE researchId=? AND candidateRef=?')
    .run(JSON.stringify({ promote: decision.promote, reason: decision.reason }), proposed.runId, proposed.candidateRef)
  publish('decision', decision)
  if (!decision.promote) return { status: 'rejected', activeRef: base }
  const active = z.object({ activeRef: shaRef }).parse(read('decision'))
  const next = manifest.tasks.length - 1
  const baseline = trial(next, 'next-baseline', base)
  const candidate = trial(next, 'next-active', active.activeRef)
  const transfer = decide(store, development, [{ baseline, candidate }])
  store.db
    .prepare('UPDATE proposals SET transfer=? WHERE researchId=? AND candidateRef=?')
    .run(JSON.stringify({ promote: transfer.promote, reason: transfer.reason }), proposed.runId, proposed.candidateRef)
  publish('transfer', transfer)
  return { status: transfer.promote ? 'confirmed' : 'rolled-back', activeRef: transfer.activeRef }
}

try {
  const outcome = cycle()
  publish('result', { ...outcome, frozen })
  console.log(JSON.stringify(outcome))
} finally {
  store.close()
}

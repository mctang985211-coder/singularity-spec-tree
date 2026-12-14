import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { Store } from '../src/store.ts'
import { validateAtifTrajectory } from './atif/schema.mjs'
import { buildAtifTrajectory } from './atif/trajectory.mjs'

export * from './atif/schema.mjs'
export { buildAtifTrajectory }

/** @param {string[]} argv */
function parseCliArgs(argv) {
  /** @type {string[]} */
  const positional = []
  let outPath, ablationPath, includePrivate = false
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]
    if (arg === '--out' || arg === '--ablation') {
      const val = argv[++i]
      if (!val) throw new Error(`Missing value for ${arg}`)
      if (arg === '--out') outPath = resolve(val)
      else ablationPath = resolve(val)
    } else if (arg === '--include-private') {
      includePrivate = true
    } else if (arg.startsWith('-')) {
      throw new Error(`Unknown CLI flag: ${arg}`)
    } else {
      positional.push(arg)
    }
  }
  if (positional.length !== 2) {
    throw new Error('Usage: node scripts/export-atif.mjs <store-dir> <run-id> [--out <path.json>] [--ablation <ablation.json>] [--include-private]')
  }
  return { storeDir: resolve(positional[0]), runId: positional[1], outPath, ablationPath, includePrivate }
}

if (import.meta.main) {
  const { storeDir, runId, outPath, ablationPath, includePrivate } = parseCliArgs(process.argv.slice(2))
  const ablation = ablationPath ? JSON.parse(readFileSync(ablationPath, 'utf8')) : undefined
  const store = Store.openReadOnly(storeDir)
  try {
    const validated = validateAtifTrajectory(buildAtifTrajectory(store, runId, { ablation, redactPrivate: !includePrivate }))
    const json = JSON.stringify(validated, null, 2) + '\n'
    if (outPath) {
      mkdirSync(dirname(outPath), { recursive: true })
      writeFileSync(outPath, json, 'utf8')
      console.log(JSON.stringify({
        outPath,
        schema_version: validated.schema_version,
        session_id: validated.session_id,
        trajectory_id: validated.trajectory_id,
        root_steps: validated.steps.length,
        subagent_trajectories: validated.subagent_trajectories?.length ?? 0,
        final_metrics: validated.final_metrics,
      }, null, 2))
    } else {
      process.stdout.write(json)
    }
  } finally {
    store.close()
  }
}

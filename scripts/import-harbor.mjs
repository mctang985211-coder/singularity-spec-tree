import { execFileSync } from 'node:child_process'
import {
  copyFileSync,
  chmodSync,
  existsSync,
  lstatSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  writeFileSync,
} from 'node:fs'
import { basename, dirname, join, resolve } from 'node:path'
import { TextDecoder } from 'node:util'
import { caseDefinition, relPath } from '../src/schema.ts'

const SKIP_ENV_FILES = new Set(['Dockerfile', 'docker-compose.yml', 'docker-compose.yaml'])
const utf8Decoder = new TextDecoder('utf-8', { fatal: true })

/** Parse Harbor task.toml using the standard TOML parser in Python 3.11+.
 * @param {string} text
 * @returns {Record<string, unknown>}
 */
export function parseSimpleToml(text) {
  const script = [
    'import json, sys, tomllib',
    'json.dump(tomllib.load(sys.stdin.buffer), sys.stdout, default=str, allow_nan=False)',
  ].join('\n')
  const output = execFileSync('python3', ['-c', script], { input: text, encoding: 'utf8' })
  return JSON.parse(output)
}

/**
 * @param {string} srcDir
 * @param {(rel: string, abs: string, st: import('node:fs').Stats) => void} visitor
 * @param {string} [prefix]
 */
function walkFiles(srcDir, visitor, prefix = '') {
  for (const name of readdirSync(srcDir).sort()) {
    const abs = join(srcDir, name)
    const rel = prefix ? `${prefix}/${name}` : name
    const st = lstatSync(abs)
    if (st.isSymbolicLink()) throw new Error(`Symlink is not permitted during Harbor import: ${rel}`)
    if (st.isDirectory()) walkFiles(abs, visitor, rel)
    else if (st.isFile()) visitor(rel, abs, st)
    else throw new Error(`Unsupported file type during Harbor import: ${rel}`)
  }
}

/** @param {string} val */
function shQuote(val) {
  return `'${val.replaceAll("'", "'\"'\"'")}'`
}

/**
 * Import a Harbor task directory into a Spec-Tree case directory.
 * @param {string} taskDir
 * @param {string} outDir
 * @param {{
 *   outputs?: string[]
 *   model?: string
 *   effort?: string
 *   provider?: string
 *   mode?: 'spec-tree' | 'leaf-only'
 *   workdir?: string
 * }} [options]
 */
export function importHarborTask(taskDir, outDir, options = {}) {
  const srcRoot = resolve(taskDir)
  const dstRoot = resolve(outDir)
  if (!existsSync(srcRoot) || !lstatSync(srcRoot).isDirectory()) {
    throw new Error(`Harbor task directory not found: ${srcRoot}`)
  }
  const instructionPath = join(srcRoot, 'instruction.md')
  if (!existsSync(instructionPath)) throw new Error(`Missing required instruction.md in ${srcRoot}`)
  const instruction = readFileSync(instructionPath, 'utf8').trim()
  if (!instruction) throw new Error(`Harbor instruction.md is empty in ${srcRoot}`)

  const tomlPath = join(srcRoot, 'task.toml')
  /** @type {Record<string, unknown>} */
  const parsedToml = existsSync(tomlPath) ? parseSimpleToml(readFileSync(tomlPath, 'utf8')) : {}
  const verifierCfg = /** @type {Record<string, unknown> | undefined} */ (parsedToml.verifier)
  const agentCfg = /** @type {Record<string, unknown> | undefined} */ (parsedToml.agent)
  const envCfg = /** @type {Record<string, unknown> | undefined} */ (parsedToml.environment)
  const metaCfg = /** @type {Record<string, unknown> | undefined} */ (parsedToml.metadata)

  const verifierTimeoutSec = verifierCfg?.timeout_sec
  if (verifierTimeoutSec !== undefined && (typeof verifierTimeoutSec !== 'number' || verifierTimeoutSec <= 0)) {
    throw new Error('task.toml [verifier].timeout_sec must be a positive number')
  }
  const agentTimeoutSec = agentCfg?.timeout_sec
  if (agentTimeoutSec !== undefined && (typeof agentTimeoutSec !== 'number' || agentTimeoutSec <= 0)) {
    throw new Error('task.toml [agent].timeout_sec must be a positive number')
  }
  const allowInternet = envCfg?.allow_internet ?? false
  if (typeof allowInternet !== 'boolean') {
    throw new Error('task.toml [environment].allow_internet must be a boolean')
  }
  const metaOutputs = metaCfg?.outputs
  if (metaOutputs !== undefined && (!Array.isArray(metaOutputs) || metaOutputs.some((x) => typeof x !== 'string' || !x.trim()))) {
    throw new Error('task.toml [metadata].outputs must be an array of non-empty strings')
  }

  const explicitOutputs = options.outputs?.length ? options.outputs : metaOutputs
  const usedStagingWorkspace = !explicitOutputs?.length
  const outputs = (usedStagingWorkspace ? ['workspace'] : explicitOutputs).map(relPath)
  const goal = usedStagingWorkspace
    ? `${instruction}\n\nDelivery requirement: Write all deliverable files inside workspace/ in /work (e.g., /work/workspace/<path>).`
    : instruction

  const inputsOut = join(dstRoot, 'inputs')
  mkdirSync(inputsOut, { recursive: true })
  const envDir = join(srcRoot, 'environment')
  let dockerfile = null
  if (existsSync(envDir)) {
    const dfPath = join(envDir, 'Dockerfile')
    if (existsSync(dfPath) && lstatSync(dfPath).isFile()) {
      dockerfile = readFileSync(dfPath, 'utf8')
    }
    walkFiles(envDir, (rel, abs, st) => {
      if (SKIP_ENV_FILES.has(basename(rel))) return
      const target = join(inputsOut, rel)
      mkdirSync(dirname(target), { recursive: true })
      copyFileSync(abs, target)
      chmodSync(target, st.mode & 0o777)
    })
  }

  const testsDir = join(srcRoot, 'tests')
  if (!existsSync(testsDir) || !lstatSync(testsDir).isDirectory()) {
    throw new Error(`Missing required tests/ directory in ${srcRoot}`)
  }
  if (!existsSync(join(testsDir, 'test.sh')) || !lstatSync(join(testsDir, 'test.sh')).isFile()) {
    throw new Error(`Missing required tests/test.sh in ${srcRoot}`)
  }
  const verifierOut = join(dstRoot, 'verifier')
  mkdirSync(verifierOut, { recursive: true })
  walkFiles(testsDir, (rel, abs, st) => {
    if (rel === 'run_harbor_test.sh') {
      throw new Error('Harbor tests/ cannot already contain run_harbor_test.sh')
    }
    const raw = readFileSync(abs)
    if (raw.includes(0)) throw new Error(`Harbor verifier file must be UTF-8 text (null byte): ${rel}`)
    try {
      utf8Decoder.decode(raw)
    } catch (cause) {
      throw new Error(`Harbor verifier file must be valid UTF-8 text: ${rel}`, { cause })
    }
    const target = join(verifierOut, rel)
    mkdirSync(dirname(target), { recursive: true })
    writeFileSync(target, raw)
    chmodSync(target, rel.endsWith('.sh') ? (st.mode & 0o777) | 0o111 : st.mode & 0o777)
  })

  const stageLines = usedStagingWorkspace
    ? [
        'if [ -d "$CANDIDATE_DIR/workspace" ]; then',
        '  cp -R "$CANDIDATE_DIR/workspace/." "$TARGET_DIR/"',
        'fi',
      ]
    : outputs.flatMap((out) => {
        const quotedOut = shQuote(out)
        const dirName = dirname(out)
        return [
          `if [ -e "$CANDIDATE_DIR/"${quotedOut} ]; then`,
          ...(dirName !== '.' ? [`  mkdir -p "$TARGET_DIR/"${shQuote(dirName)}`] : []),
          `  cp -R "$CANDIDATE_DIR/"${quotedOut} "$TARGET_DIR/"${quotedOut}`,
          'fi',
        ]
      })

  const test = readFileSync(join(verifierOut, 'test.sh'), 'utf8')
  const launch = test.startsWith('#!') ? '"$VERIFIER_DIR/test.sh"' : '/bin/bash "$VERIFIER_DIR/test.sh"'
  const runnerScript = [
    '#!/bin/sh',
    'set -eu',
    'TARGET_DIR="${HARBOR_WORKDIR:-/work}"',
    'CANDIDATE_DIR="${CANDIDATE_DIR:-/candidate}"',
    'VERIFIER_DIR="${VERIFIER_DIR:-/verifier}"',
    'LOGS_VERIFIER_DIR="${LOGS_VERIFIER_DIR:-/logs/verifier}"',
    'mkdir -p "$TARGET_DIR" "$LOGS_VERIFIER_DIR"',
    ...stageLines,
    'cd "$TARGET_DIR"',
    'export CANDIDATE_DIR VERIFIER_DIR LOGS_VERIFIER_DIR',
    launch,
    'if [ ! -s "$LOGS_VERIFIER_DIR/reward.txt" ] && [ ! -s "$LOGS_VERIFIER_DIR/reward.json" ]; then',
    '  echo "Harbor test produced no reward" >&2',
    '  exit 1',
    'fi',
    '',
  ].join('\n')
  writeFileSync(join(verifierOut, 'run_harbor_test.sh'), runnerScript, { encoding: 'utf8', mode: 0o755 })
  chmodSync(join(verifierOut, 'run_harbor_test.sh'), 0o755)

  const mode = options.mode ?? 'spec-tree'
  if (mode !== 'spec-tree' && mode !== 'leaf-only') {
    throw new Error(`Invalid mode "${mode}": expected spec-tree or leaf-only`)
  }
  const verifyTimeoutMs = verifierTimeoutSec ? Math.round(verifierTimeoutSec * 1000) : 120_000
  const agentTimeoutMs = agentTimeoutSec ? Math.round(agentTimeoutSec * 1000) : 600_000
  const model = options.model ?? process.env.SINGULARITY_MODEL ?? 'deepseek-v4.1-flash-1017'
  const provider = options.provider ?? process.env.SINGULARITY_PROVIDER ?? 'singularity-local'
  const effort = options.effort ?? process.env.SINGULARITY_EFFORT ?? (model === 'step-5' ? 'xhigh' : 'high')
  const outputTokens = model === 'step-5' ? 16384 : 8192

  const caseObj = caseDefinition.parse({
    name: basename(srcRoot) || 'harbor-task',
    goal,
    outputs,
    feedback: 'private',
    inputsDir: 'inputs',
    verifier: {
      dir: 'verifier',
      command: ['/bin/sh', '/verifier/run_harbor_test.sh'],
      timeoutMs: verifyTimeoutMs,
    },
    method: { planner: '', worker: '', workerFiles: {} },
    config: {
      models: {
        planner: {
          provider,
          model,
          effort,
          contextTokens: 700000,
          outputTokens,
          toolCalls: 24,
          wallMs: agentTimeoutMs,
        },
        worker: {
          provider,
          model,
          effort,
          contextTokens: 700000,
          outputTokens,
          toolCalls: 32,
          wallMs: agentTimeoutMs,
        },
      },
      budget: {
        requests: 80,
        tokens: 2000000,
        wallMs: Math.max(agentTimeoutMs, verifyTimeoutMs),
      },
      concurrency: 2,
      maxDepth: mode === 'leaf-only' ? 0 : 2,
      maxFanout: 4,
      maxRevisions: 2,
      maxArtifactBytes: 64 * 1024 * 1024,
      commandMs: 60_000,
      verifyTimeoutMs,
      network: allowInternet,
      readonly: [],
      env: options.workdir ? { HARBOR_WORKDIR: options.workdir } : {},
    },
  })

  const harborSource = {
    sourceDir: srcRoot,
    workdir: options.workdir ?? null,
    taskToml: parsedToml,
    dockerfile,
  }
  writeFileSync(join(dstRoot, 'case.json'), JSON.stringify(caseObj, null, 2) + '\n', 'utf8')
  writeFileSync(join(dstRoot, 'harbor-source.json'), JSON.stringify(harborSource, null, 2) + '\n', 'utf8')
  return { caseDef: caseObj, outDir: dstRoot, harborSource }
}

/** @param {string[]} argv */
function parseCli(argv) {
  /** @type {string[]} */
  const positional = []
  /** @type {{ outputs?: string[]; model?: string; effort?: string; mode?: 'spec-tree' | 'leaf-only'; workdir?: string }} */
  const opts = {}
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]
    if (a === '--outputs') {
      const v = argv[++i]
      if (!v) throw new Error('Missing value for --outputs')
      opts.outputs = v.split(',').map((s) => s.trim()).filter(Boolean)
    } else if (a === '--model') {
      opts.model = argv[++i]
      if (!opts.model) throw new Error('Missing value for --model')
    } else if (a === '--effort') {
      opts.effort = argv[++i]
      if (!opts.effort) throw new Error('Missing value for --effort')
    } else if (a === '--mode') {
      const m = argv[++i]
      if (m !== 'spec-tree' && m !== 'leaf-only') throw new Error(`Invalid --mode: ${String(m)}`)
      opts.mode = m
    } else if (a === '--workdir') {
      opts.workdir = argv[++i]
      if (!opts.workdir) throw new Error('Missing value for --workdir')
    } else if (a.startsWith('-')) {
      throw new Error(`Unknown flag: ${a}`)
    } else {
      positional.push(a)
    }
  }
  if (positional.length !== 2) {
    throw new Error(
      'Usage: node scripts/import-harbor.mjs <harbor-task-dir> <out-case-dir> [--outputs <path,...>] [--model <model>] [--mode spec-tree|leaf-only] [--workdir <dir>]',
    )
  }
  return { taskDir: positional[0], outDir: positional[1], opts }
}

if (import.meta.main) {
  const { taskDir, outDir, opts } = parseCli(process.argv.slice(2))
  const result = importHarborTask(taskDir, outDir, opts)
  console.log(JSON.stringify({ outDir: result.outDir, name: result.caseDef.name, outputs: result.caseDef.outputs }, null, 2))
}

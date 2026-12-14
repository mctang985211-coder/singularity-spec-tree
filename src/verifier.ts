import { existsSync, mkdirSync, mkdtempSync, readFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { isDeepStrictEqual } from 'node:util'
import { ToolArgsError } from '@deepseek-ai/dsh-tools'
import { z } from 'zod'
import { verificationPassed } from './evidence.ts'
import type { RuntimeDeps } from './planner.ts'
import { bwrapBackend, commandOutputPreview, removeSandboxWorkspace, type SandboxBackend } from './sandbox.ts'
import {
  relPath, verifierSpec,
  type MountSpec, type TaskNode, type VerifierOrigin, type VerifierReceipt, type VerifierSpec,
} from './schema.ts'
import { toErr, type Store } from './store.ts'
import { materializeUpstreams } from './upstream.ts'

const MAX_LOG_CHARS = 32_768
export const verifierRejectionExitCode = 10

type HarborMetric = number | boolean | string
type HarborReward = { reward?: number; metrics?: Record<string, HarborMetric>; error?: string }

function parseRewardTxt(txtPath: string): { reward: number } | { error: string } {
  const s = readFileSync(txtPath, 'utf8').trim()
  if (!/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/u.test(s)) return { error: `Invalid Harbor reward.txt: ${JSON.stringify(s)}` }
  const reward = Number(s)
  return Number.isFinite(reward) ? { reward } : { error: `Non-finite Harbor reward.txt: ${s}` }
}

function readHarborReward(dir: string): HarborReward | null {
  const jsonPath = join(dir, 'reward.json')
  const txtPath = join(dir, 'reward.txt')
  const hasJson = existsSync(jsonPath)
  if (!hasJson && !existsSync(txtPath)) return null
  if (!hasJson) return parseRewardTxt(txtPath)
  const rawText = readFileSync(jsonPath, 'utf8').trim()
  if (!rawText) return { error: 'Harbor reward.json is empty' }
  let parsed: unknown
  try {
    parsed = JSON.parse(rawText) as unknown
  } catch (cause) {
    return { error: `Invalid Harbor reward.json: ${toErr(cause).message}` }
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) return { error: 'Harbor reward.json must be a JSON object' }
  const metrics: Record<string, HarborMetric> = {}
  for (const [k, v] of Object.entries(parsed)) {
    if (typeof v === 'boolean' || typeof v === 'string' || (typeof v === 'number' && Number.isFinite(v))) metrics[k] = v
    else return { error: `Invalid Harbor reward.json metric "${k}"` }
  }
  if (Object.hasOwn(metrics, 'reward')) {
    return typeof metrics.reward === 'number' ? { reward: metrics.reward, metrics } : { error: 'Harbor reward.json "reward" must be a finite number' }
  }
  if (existsSync(txtPath)) {
    const txt = parseRewardTxt(txtPath)
    return 'error' in txt ? txt : { reward: txt.reward, metrics }
  }
  const vals = Object.values(metrics)
  if (vals.length === 1 && typeof vals[0] === 'number') return { reward: vals[0], metrics }
  return { metrics, error: 'Harbor metrics require a numeric reward field or reward.txt' }
}

export const repairVerifierArgs = z.strictObject({
  edits: z.array(z.strictObject({
    path: z.string().min(1),
    oldText: z.string().min(1),
    newText: z.string(),
  })),
  command: verifierSpec.shape.command.optional(),
  timeoutMs: z.number().int().positive().optional(),
})

export function applyVerifierRepair(base: VerifierSpec, args: z.infer<typeof repairVerifierArgs>): VerifierSpec {
  const { edits, command = base.command, timeoutMs = base.timeoutMs } = args
  const files = { ...base.files }
  for (const [index, { path, oldText, newText }] of edits.entries()) {
    const field = `edits[${String(index)}]`
    const file = path.replace(/^\/verifier\//, '')
    if (!Object.hasOwn(files, file)) throw new ToolArgsError([`${field}.path: unknown verifier file "${path}".`])
    const source = files[file]
    const start = source.indexOf(oldText)
    if (start < 0 || source.indexOf(oldText, start + 1) >= 0) {
      throw new ToolArgsError([`${field}.oldText: expected exactly one literal match in "${path}". Use the current source and include enough context to make the match unique.`])
    }
    files[file] = source.slice(0, start) + newText + source.slice(start + oldText.length)
  }
  if (isDeepStrictEqual(files, base.files) && isDeepStrictEqual(command, base.command) && timeoutMs === base.timeoutMs) {
    throw new ToolArgsError(['edits: repair must change the verifier.'])
  }
  const result = verifierSpec.safeParse({ command, files, timeoutMs })
  if (!result.success) throw new ToolArgsError([result.error.message])
  return result.data
}

function clip(text: string): string {
  if (text.length <= MAX_LOG_CHARS) return text
  return (
    text.slice(0, MAX_LOG_CHARS / 2) +
    `\n... [clipped ${String(text.length - MAX_LOG_CHARS)} chars] ...\n` +
    text.slice(-MAX_LOG_CHARS / 2)
  )
}

export function storeVerifierFiles(store: Store, spec: VerifierSpec, maxBytes?: number): string {
  return store.putTextFiles('verifier', spec.files, 0o755, maxBytes)
}

export async function runVerifier(p: {
  store: Store
  spec: VerifierSpec
  verifierRef: string
  origin: VerifierOrigin
  candidateRef: string
  inputsRef: string
  interfaceRef: string | null
  upstreamRefs?: Readonly<Record<string, string>>
  inheritedRefs?: Readonly<Record<string, string>>
  upstreamPlaceholders?: readonly string[]
  inheritedPlaceholders?: readonly string[]
  extraReadonly?: readonly MountSpec[]
  sandbox?: SandboxBackend
  env?: Readonly<Record<string, string>>
  network?: boolean
  timeoutMs?: number
  signal?: AbortSignal
}): Promise<{ receipt: VerifierReceipt; receiptRef: string }> {
  const scratch = mkdtempSync(join(tmpdir(), 'spec-tree-verify-'))
  try {
    const workDir = join(scratch, 'work'), verifierDir = join(scratch, 'verifier')
    const candidateDir = join(scratch, 'candidate'), inputDir = join(scratch, 'input')
    const interfaceDir = join(scratch, 'interface'), upstreamDir = join(scratch, 'upstream')
    const inheritedDir = join(scratch, 'inherited'), assembledDir = join(scratch, 'assembled')
    const isRootOracle = p.origin === 'root-oracle'
    const logsVerifierDir = isRootOracle ? join(scratch, 'logs-verifier') : null
    for (const d of [workDir, verifierDir, candidateDir, inputDir, interfaceDir, ...(logsVerifierDir ? [logsVerifierDir] : [])]) {
      mkdirSync(d, { recursive: true })
    }
    p.store.materialize(p.verifierRef, verifierDir)
    p.store.materialize(p.candidateRef, candidateDir)
    p.store.materialize(p.inputsRef, inputDir)
    if (p.interfaceRef) p.store.materialize(p.interfaceRef, interfaceDir)
    materializeUpstreams(p.store, upstreamDir, p.upstreamRefs, p.upstreamPlaceholders)
    materializeUpstreams(p.store, inheritedDir, p.inheritedRefs, p.inheritedPlaceholders)
    const mountAssembled = !isRootOracle
    if (mountAssembled) {
      const ref = p.store.composeArtifacts([
        { owner: 'candidate', ref: p.candidateRef },
        ...Object.entries(p.upstreamRefs ?? {}).map(([key, ref]) => ({ owner: `upstream/${key}`, ref })),
      ])
      p.store.materialize(ref, assembledDir)
    }

    const sandbox = (p.sandbox ?? bwrapBackend).create({
      work: workDir,
      readonly: [
        ...(p.extraReadonly ?? []),
        { source: verifierDir, target: '/verifier' },
        { source: candidateDir, target: '/candidate' },
        { source: inputDir, target: '/input' },
        { source: interfaceDir, target: '/interface' },
        { source: upstreamDir, target: '/upstream' },
        { source: inheritedDir, target: '/inherited' },
        ...(mountAssembled ? [{ source: assembledDir, target: '/assembled' }] : []),
      ],
      ...(logsVerifierDir ? { writable: [{ source: logsVerifierDir, target: '/logs/verifier' }] } : {}),
      env: p.env,
      network: p.network ?? false,
    })

    const res = await sandbox.run(p.spec.command, {
      timeoutMs: Math.min(p.timeoutMs ?? p.spec.timeoutMs, p.spec.timeoutMs),
      signal: p.signal,
    })

    const baseError = res.timedOut ? 'timeout'
      : res.cancelled ? 'cancelled'
      : res.truncated ? 'output limit exceeded'
      : res.code === null ? `terminated (${res.signal ?? 'no exit code'})`
      : res.code !== 0 && res.code !== verifierRejectionExitCode
        ? `unexpected verifier exit ${String(res.code)} (expected 0 or ${String(verifierRejectionExitCode)})`
      : null
    const harbor = logsVerifierDir ? readHarborReward(logsVerifierDir) : null
    const executionError = baseError ?? harbor?.error
    const receipt: VerifierReceipt = {
      passed: !executionError && verificationPassed(res.code, harbor?.reward),
      exitCode: res.code,
      timedOut: res.timedOut,
      ...(executionError ? { executionError } : {}),
      stdout: clip(res.stdout),
      stderr: clip(res.stderr),
      elapsedMs: Math.round(res.elapsedMs),
      origin: p.origin,
      verifierRef: p.verifierRef,
      candidateRef: p.candidateRef,
      ...(p.inheritedRefs && Object.keys(p.inheritedRefs).length ? { inheritedRefs: p.inheritedRefs } : {}),
      ...(p.upstreamRefs && Object.keys(p.upstreamRefs).length ? { upstreamRefs: p.upstreamRefs } : {}),
      ...(harbor?.reward !== undefined ? { reward: harbor.reward } : {}),
      ...(harbor?.metrics ? { metrics: harbor.metrics } : {}),
    }
    const receiptRef = p.store.putJson(receipt)
    return { receipt, receiptRef }
  } finally {
    removeSandboxWorkspace(scratch)
  }
}

function stubFilePath(rawOut: string, verifierSource = ''): string {
  const normalizedRaw = rawOut.replaceAll('\\', '/').trim()
  const clean = relPath(rawOut)
  if (normalizedRaw.endsWith('/')) return `${clean}/__spec_tree_stub__.txt`
  if (basename(clean).includes('.')) return clean
  const escaped = clean.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const dirPathPattern = new RegExp(
    `(?:/|['"])${escaped}/|['"][^'"\\n]*?/${escaped}['"]\\s*\\)?\\s*/|path\\.join\\([^)\\n]*['"]${escaped}['"]\\s*,`,
    'u',
  )
  if (dirPathPattern.test(verifierSource)) return `${clean}/__spec_tree_stub__.txt`
  const dirOpPattern = new RegExp(
    `(?:listdir|iterdir|rglob|glob|is_dir|isdir|walk)\\s*\\([^)\\n]*${escaped}|(?:test|\\[)\\s+-d\\s+[^\\n;]*${escaped}|${escaped}[^\\n]*\\.(?:iterdir|rglob|glob|is_dir)\\b`,
    'u',
  )
  if (dirOpPattern.test(verifierSource)) return `${clean}/__spec_tree_stub__.txt`
  const bindingPattern = new RegExp(`\\b([A-Za-z_][A-Za-z0-9_]*)\\s*=[^\\n]*\\/${escaped}(?:['"\\s)]|$)`, 'gu')
  for (const match of verifierSource.matchAll(bindingPattern)) {
    const name = match[1]
    const varDirPattern = new RegExp(
      `\\b${name}\\.(?:iterdir|rglob|glob|is_dir)\\b|\\b(?:listdir|isdir|walk)\\s*\\(\\s*${name}\\b|(?:test|\\[)\\s+-d\\s+["']?\\$\\{?${name}\\b|\\b${name}\\s*/\\s*['"]|["']?\\$\\{?${name}\\}?["']?/`,
      'u',
    )
    if (varDirPattern.test(verifierSource)) return `${clean}/__spec_tree_stub__.txt`
  }
  return clean
}

export function assertVerifierContract(spec: VerifierSpec): string[] {
  const declaredFiles = Object.keys(spec.files).map(relPath)
  const executesDeclaredFile = declaredFiles.some((f) => spec.command.includes(`/verifier/${f}`))
  if (!executesDeclaredFile) {
    throw new Error('Verifier command must execute a declared script file under /verifier/')
  }
  const combinedSource = Object.values(spec.files).join('\n')
  if (!combinedSource.includes('/candidate') && !combinedSource.includes('/assembled')) {
    throw new Error('Verifier script must reference /candidate or /assembled')
  }
  return declaredFiles
}

export async function sanityCheckVerifier(p: {
  store: Store
  spec: VerifierSpec
  outputs?: readonly string[]
  inputsRef: string
  interfaceRef: string | null
  upstreamPlaceholders?: readonly string[]
  inheritedPlaceholders?: readonly string[]
  extraReadonly?: readonly MountSpec[]
  sandbox?: SandboxBackend
  env?: Readonly<Record<string, string>>
  maxBytes?: number
  signal?: AbortSignal
}): Promise<{ verifierRef: string }> {
  const declaredFiles = assertVerifierContract(p.spec)
  const verifierRef = storeVerifierFiles(p.store, p.spec, p.maxBytes)

  const scratch = mkdtempSync(join(tmpdir(), 'spec-tree-syntax-'))
  try {
    const workDir = join(scratch, 'work')
    const verifierDir = join(scratch, 'verifier')
    mkdirSync(workDir, { recursive: true })
    mkdirSync(verifierDir, { recursive: true })
    p.store.materialize(verifierRef, verifierDir)
    const sandbox = (p.sandbox ?? bwrapBackend).create({
      work: workDir,
      writable: [{ source: verifierDir, target: '/verifier' }],
      env: p.env,
      network: false,
    })
    for (const file of declaredFiles) {
      const f = `/verifier/${file}`
      const cmd = f.endsWith('.py')
        ? ['/runtime/python3', '-m', 'py_compile', f]
        : f.endsWith('.sh')
          ? ['/bin/bash', '-n', f]
          : f.endsWith('.mjs') || f.endsWith('.js')
            ? ['/runtime/node', '--check', f]
            : null
      if (!cmd) continue
      const r = await sandbox.run(cmd, { timeoutMs: 15_000, signal: p.signal })
      p.signal?.throwIfAborted()
      if (r.code !== 0) {
        const diagnostic = (r.stderr || r.stdout).trim()
        throw new Error(`Verifier syntax check failed for ${file}: ${diagnostic}`)
      }
    }
  } finally {
    removeSandboxWorkspace(scratch)
  }

  const mutants: { name: string; files: Record<string, string> }[] = [
    { name: 'empty-candidate', files: {} },
  ]
  if (p.outputs?.length) {
    const combinedSource = Object.values(p.spec.files).join('\n')
    const stubPaths = p.outputs.map((out) => stubFilePath(out, combinedSource))
    mutants.push(
      { name: 'zero-byte-stubs', files: Object.fromEntries(stubPaths.map((path) => [path, ''])) },
      {
        name: 'corrupt-payload-stubs',
        files: Object.fromEntries(stubPaths.map((path) => [path, '__SPEC_TREE_INVALID_PAYLOAD__\n'])),
      },
    )
  }

  for (const mutant of mutants) {
    const { receipt } = await runVerifier({
      store: p.store, spec: p.spec, verifierRef, origin: 'planner-spec',
      candidateRef: p.store.putTextFiles('artifact', mutant.files),
      inputsRef: p.inputsRef, interfaceRef: p.interfaceRef,
      upstreamPlaceholders: p.upstreamPlaceholders, inheritedPlaceholders: p.inheritedPlaceholders,
      extraReadonly: p.extraReadonly, sandbox: p.sandbox, env: p.env, network: false, timeoutMs: 20_000, signal: p.signal,
    })
    p.signal?.throwIfAborted()
    if (receipt.executionError) {
      const detail = (receipt.stderr || receipt.stdout).trim().slice(-400)
      throw new Error(`Verifier sanity check execution error on ${mutant.name}: ${receipt.executionError}${detail ? `: ${detail}` : ''}`)
    }
    if (receipt.passed) {
      throw new Error(`Rubber-stamp verifier rejected (${mutant.name}): exited 0 on invalid candidate. Exit ${String(verifierRejectionExitCode)} when required outputs or behaviors are missing or invalid.`)
    }
  }
  return { verifierRef }
}

export async function admitChildVerifier(
  deps: RuntimeDeps,
  p: {
    spec: VerifierSpec; outputs: readonly string[]; inputsRef: string; interfaceRef: string | null
    dependsOn: string[]; inheritedPlaceholders: string[]; signal: AbortSignal; label: string
  },
): Promise<string> {
  try {
    const { verifierRef } = await sanityCheckVerifier({
      store: deps.store, spec: p.spec, outputs: p.outputs, inputsRef: p.inputsRef, interfaceRef: p.interfaceRef,
      upstreamPlaceholders: p.dependsOn, inheritedPlaceholders: p.inheritedPlaceholders,
      extraReadonly: deps.config.readonly, sandbox: deps.sandbox, env: deps.config.env,
      maxBytes: deps.config.maxArtifactBytes, signal: p.signal,
    })
    return verifierRef
  } catch (cause) {
    p.signal.throwIfAborted()
    throw new ToolArgsError([`${p.label}: ${toErr(cause).message}`])
  }
}

export async function dryRunVerifier(
  deps: RuntimeDeps,
  p: {
    spec: VerifierSpec; candidateFiles: Record<string, string>; inputsRef: string; interfaceRef: string | null
    dependsOn: readonly string[]; inheritedPlaceholders: readonly string[]; signal: AbortSignal
  },
) {
  p.signal.throwIfAborted()
  let verifierRef: string
  let candidateRef: string
  try {
    assertVerifierContract(p.spec)
    verifierRef = storeVerifierFiles(deps.store, p.spec, deps.config.maxArtifactBytes)
    candidateRef = deps.store.putTextFiles('artifact', p.candidateFiles, 0o644, deps.config.maxArtifactBytes)
  } catch (cause) {
    throw new ToolArgsError([toErr(cause).message])
  }
  const { receipt } = await runVerifier({
    store: deps.store, spec: p.spec, verifierRef, origin: 'planner-spec', candidateRef,
    inputsRef: p.inputsRef, interfaceRef: p.interfaceRef,
    upstreamPlaceholders: p.dependsOn, inheritedPlaceholders: p.inheritedPlaceholders,
    extraReadonly: deps.config.readonly, sandbox: deps.sandbox, env: deps.config.env,
    network: false, timeoutMs: Math.min(20_000, p.spec.timeoutMs), signal: p.signal,
  })
  p.signal.throwIfAborted()
  return {
    passed: receipt.passed, exitCode: receipt.exitCode, timedOut: receipt.timedOut,
    executionError: receipt.executionError ?? null,
    stdout: commandOutputPreview(receipt.stdout), stderr: commandOutputPreview(receipt.stderr), elapsedMs: receipt.elapsedMs,
  }
}

export type VerifyDeliveryDeps = Pick<RuntimeDeps, 'store' | 'config'> & { readonly sandbox?: SandboxBackend }

export function verifyDelivery(
  deps: VerifyDeliveryDeps,
  node: TaskNode,
  candidateRef: string,
  dependencies: { upstreamRefs: Readonly<Record<string, string>>; inheritedRefs: Readonly<Record<string, string>> },
  signal: AbortSignal,
) {
  return runVerifier({
    store: deps.store, spec: node.verifier, verifierRef: node.verifierRef, origin: node.verifierOrigin,
    candidateRef, inputsRef: node.inputsRef, interfaceRef: node.interfaceRef,
    upstreamRefs: dependencies.upstreamRefs, inheritedRefs: dependencies.inheritedRefs,
    extraReadonly: deps.config.readonly, sandbox: deps.sandbox, env: deps.config.env,
    network: false, timeoutMs: deps.config.verifyTimeoutMs, signal,
  })
}

import { mkdirSync, mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { isDeepStrictEqual } from 'node:util'
import { ToolArgsError } from '@deepseek-ai/dsh-tools'
import { z } from 'zod'
import type { RuntimeDeps } from './planner.ts'
import { removeSandboxWorkspace, Sandbox } from './sandbox.ts'
import {
  relPath,
  verifierSpec,
  type MountSpec,
  type TaskNode,
  type VerifierOrigin,
  type VerifierReceipt,
  type VerifierSpec,
} from './schema.ts'
import { toErr, type Store } from './store.ts'
import { materializeUpstreams } from './upstream.ts'

const MAX_LOG_CHARS = 32_768
export const verifierRejectionExitCode = 10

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

export function storeVerifierFiles(store: Store, spec: VerifierSpec): string {
  return store.putTextFiles('verifier', spec.files, 0o755)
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
  env?: Readonly<Record<string, string>>
  network?: boolean
  timeoutMs?: number
  signal?: AbortSignal
}): Promise<{ receipt: VerifierReceipt; receiptRef: string }> {
  const scratch = mkdtempSync(join(tmpdir(), 'spec-tree-verify-'))
  try {
    const workDir = join(scratch, 'work')
    const verifierDir = join(scratch, 'verifier')
    const candidateDir = join(scratch, 'candidate')
    const inputDir = join(scratch, 'input')
    const interfaceDir = join(scratch, 'interface')
    const upstreamDir = join(scratch, 'upstream')
    const inheritedDir = join(scratch, 'inherited')
    const assembledDir = join(scratch, 'assembled')
    for (const d of [workDir, verifierDir, candidateDir, inputDir, interfaceDir]) {
      mkdirSync(d, { recursive: true })
    }
    p.store.materialize(p.verifierRef, verifierDir)
    p.store.materialize(p.candidateRef, candidateDir)
    p.store.materialize(p.inputsRef, inputDir)
    if (p.interfaceRef) p.store.materialize(p.interfaceRef, interfaceDir)
    materializeUpstreams(p.store, upstreamDir, p.upstreamRefs, p.upstreamPlaceholders)
    materializeUpstreams(p.store, inheritedDir, p.inheritedRefs, p.inheritedPlaceholders)
    const mountAssembled = p.origin !== 'root-oracle'
    if (mountAssembled) {
      const ref = p.store.composeArtifacts([
        { owner: 'candidate', ref: p.candidateRef },
        ...Object.entries(p.upstreamRefs ?? {}).map(([key, ref]) => ({ owner: `upstream/${key}`, ref })),
      ])
      p.store.materialize(ref, assembledDir)
    }

    const sandbox = new Sandbox({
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
      env: p.env,
      network: p.network ?? false,
    })

    const res = await sandbox.run(p.spec.command, {
      timeoutMs: Math.min(p.timeoutMs ?? p.spec.timeoutMs, p.spec.timeoutMs),
      signal: p.signal,
    })

    const executionError = res.timedOut ? 'timeout'
      : res.cancelled ? 'cancelled'
      : res.truncated ? 'output limit exceeded'
      : res.code === null ? `terminated (${res.signal ?? 'no exit code'})`
      : res.code !== 0 && res.code !== verifierRejectionExitCode
        ? `unexpected verifier exit ${String(res.code)} (expected 0 or ${String(verifierRejectionExitCode)})`
      : null
    const passed = res.code === 0 && executionError === null
    const receipt: VerifierReceipt = {
      passed,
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
  const dirPattern = new RegExp(`/${escaped}/|${escaped}['"]\\s*/|listdir|iterdir|rglob|glob|is_dir|isdir|os\\.walk|(?:test|\\[)\\s+-d\\b`, 'u')
  const filePattern = new RegExp(`/${escaped}['"]|is_file|isfile|read_text|readFileSync|open\\([^)]*${escaped}|(?:test|\\[)\\s+-f\\b`, 'u')
  if (dirPattern.test(verifierSource)) return `${clean}/__spec_tree_stub__.txt`
  if (filePattern.test(verifierSource)) return clean
  return `${clean}/__spec_tree_stub__.txt`
}

function assertVerifierContract(spec: VerifierSpec): string[] {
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
  env?: Readonly<Record<string, string>>
  signal?: AbortSignal
}): Promise<{ verifierRef: string }> {
  const declaredFiles = assertVerifierContract(p.spec)
  const verifierRef = storeVerifierFiles(p.store, p.spec)

  const scratch = mkdtempSync(join(tmpdir(), 'spec-tree-syntax-'))
  try {
    const workDir = join(scratch, 'work')
    const verifierDir = join(scratch, 'verifier')
    mkdirSync(workDir, { recursive: true })
    mkdirSync(verifierDir, { recursive: true })
    p.store.materialize(verifierRef, verifierDir)
    const sandbox = new Sandbox({
      work: workDir,
      readonly: [{ source: verifierDir, target: '/verifier' }],
      env: p.env,
      network: false,
    })
    for (const file of declaredFiles) {
      const f = `/verifier/${file}`
      let cmd: string[] | null = null
      if (f.endsWith('.py')) {
        cmd = [
          '/runtime/python3',
          '-c',
          'import ast, sys; ast.parse(open(sys.argv[1], encoding="utf-8").read(), filename=sys.argv[1])',
          f,
        ]
      } else if (f.endsWith('.mjs') || f.endsWith('.js')) {
        cmd = ['/runtime/node', '--check', f]
      } else if (f.endsWith('.sh')) {
        cmd = ['/bin/bash', '-n', f]
      }
      if (!cmd) continue
      const r = await sandbox.run(cmd, { timeoutMs: 15_000, signal: p.signal })
      if (r.code !== 0) {
        throw new Error(`Verifier syntax check failed for ${file}: ${(r.stderr || r.stdout).trim()}`)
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
      store: p.store,
      spec: p.spec,
      verifierRef,
      origin: 'planner-spec',
      candidateRef: p.store.putTextFiles('artifact', mutant.files),
      inputsRef: p.inputsRef,
      interfaceRef: p.interfaceRef,
      upstreamPlaceholders: p.upstreamPlaceholders,
      inheritedPlaceholders: p.inheritedPlaceholders,
      extraReadonly: p.extraReadonly,
      env: p.env,
      network: false,
      timeoutMs: 20_000,
      signal: p.signal,
    })
    p.signal?.throwIfAborted()
    if (receipt.executionError) {
      const detail = (receipt.stderr || receipt.stdout).trim().slice(-400)
      throw new Error(
        `Verifier sanity check execution error on ${mutant.name}: ${receipt.executionError}${detail ? `: ${detail}` : ''}`,
      )
    }
    if (receipt.passed) {
      throw new Error(
        `Rubber-stamp verifier rejected (${mutant.name}): exited 0 on invalid candidate. Exit ${String(verifierRejectionExitCode)} when required outputs or behaviors are missing or invalid.`,
      )
    }
  }
  return { verifierRef }
}

export async function admitChildVerifier(
  deps: RuntimeDeps,
  p: {
    spec: VerifierSpec
    outputs: readonly string[]
    inputsRef: string
    interfaceRef: string | null
    dependsOn: string[]
    inheritedPlaceholders: string[]
    signal: AbortSignal
    label: string
  },
): Promise<string> {
  try {
    const { verifierRef } = await sanityCheckVerifier({
      store: deps.store,
      spec: p.spec,
      outputs: p.outputs,
      inputsRef: p.inputsRef,
      interfaceRef: p.interfaceRef,
      upstreamPlaceholders: p.dependsOn,
      inheritedPlaceholders: p.inheritedPlaceholders,
      extraReadonly: deps.config.readonly,
      env: deps.config.env,
      signal: p.signal,
    })
    return verifierRef
  } catch (cause) {
    throw new ToolArgsError([`${p.label}: ${toErr(cause).message}`])
  }
}

export function verifyDelivery(
  deps: Pick<RuntimeDeps, 'store' | 'config'>,
  node: TaskNode,
  candidateRef: string,
  dependencies: { upstreamRefs: Readonly<Record<string, string>>; inheritedRefs: Readonly<Record<string, string>> },
  signal: AbortSignal,
) {
  return runVerifier({
    store: deps.store,
    spec: node.verifier,
    verifierRef: node.verifierRef,
    origin: node.verifierOrigin,
    candidateRef,
    inputsRef: node.inputsRef,
    interfaceRef: node.interfaceRef,
    upstreamRefs: dependencies.upstreamRefs,
    inheritedRefs: dependencies.inheritedRefs,
    extraReadonly: deps.config.readonly,
    env: deps.config.env,
    network: false,
    timeoutMs: deps.config.verifyTimeoutMs,
    signal,
  })
}

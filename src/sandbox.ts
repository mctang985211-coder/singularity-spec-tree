import { spawn } from 'node:child_process'
import { chmodSync, existsSync, lstatSync, readdirSync, realpathSync, rmSync } from 'node:fs'
import { basename, dirname, join } from 'node:path'
import type { Readable } from 'node:stream'
import { fileURLToPath } from 'node:url'
import { z } from 'zod'
import { fileSchemas } from './schema.ts'
import { toErr } from './store.ts'
import { tool } from './llm.ts'

export type SandboxPolicy = {
  work: string
  readonly?: readonly { source: string; target: string }[]
  writable?: readonly { source: string; target: string }[]
  env?: Readonly<Record<string, string>>
  network?: boolean
  temporaryDirectory?: string
}

export type RunOptions = {
  stdin?: string | Uint8Array
  signal?: AbortSignal
  timeoutMs?: number
  maxOutputBytes?: number
}

export type RunResult = {
  code: number | null
  signal: NodeJS.Signals | null
  stdout: string
  stderr: string
  timedOut: boolean
  cancelled: boolean
  truncated: boolean
  elapsedMs: number
  cleanupConfirmed: true
}

export type FileRequest = {
  [K in keyof typeof fileSchemas]: { operation: K } & z.infer<(typeof fileSchemas)[K]>
}[keyof typeof fileSchemas]

export type FileResult =
  | { entries: { name: string; kind: string }[] }
  | { text: string; startLine: number; endLine: number; totalLines: number; truncated: boolean }
  | { writtenBytes: number }

export interface SandboxInstance {
  readonly policy: SandboxPolicy
  run(command: readonly string[], options?: RunOptions): Promise<RunResult>
  file(request: FileRequest, signal?: AbortSignal): Promise<FileResult>
  assertIdle(): void
  drain(): Promise<void>
}

export interface SandboxBackend {
  create(policy: SandboxPolicy): SandboxInstance
}

type SandboxProcess = {
  readonly pid: number | undefined
  cancel(): void
  done: Promise<RunResult>
}

const helper = fileURLToPath(new URL('./fs-op.mjs', import.meta.url))
const BASE_ARGS =
  '--unshare-all --die-with-parent --new-session --sync-fd 3 --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 --dev /dev --proc /proc'.split(
    ' ',
  )

function makeDirectoriesRemovable(path: string): void {
  const stat = lstatSync(path)
  if (!stat.isDirectory()) return
  if ((stat.mode & 0o700) !== 0o700) chmodSync(path, (stat.mode & 0o777) | 0o700)
  for (const entry of readdirSync(path, { withFileTypes: true })) {
    if (entry.isDirectory()) makeDirectoriesRemovable(join(path, entry.name))
  }
}

export function removeSandboxWorkspace(path: string): void {
  try {
    try {
      rmSync(path, { recursive: true, force: true })
    } catch (cause) {
      const code = (cause as NodeJS.ErrnoException).code
      if (code !== 'EACCES' && code !== 'EPERM') throw cause
      makeDirectoriesRemovable(path)
      rmSync(path, { recursive: true, force: true })
    }
  } catch (cause) {
    console.warn(`Could not remove sandbox workspace ${path}: ${toErr(cause).message}`)
  }
}

function pythonMountArgs(bin: string): string[] {
  if (bin.startsWith('/usr/')) return ['--ro-bind', bin, '/runtime/python3']
  if (bin.startsWith('/nix/store/')) {
    return ['--symlink', bin, '/runtime/python3']
  }
  const prefix = dirname(dirname(bin))
  const runtimeBin = `/runtime/python-home/bin/${basename(bin)}`
  const args = ['--ro-bind', bin, runtimeBin, '--symlink', runtimeBin, '/runtime/python3']
  for (const dir of ['lib', 'lib64']) {
    const source = join(prefix, dir)
    if (existsSync(source)) args.push('--ro-bind', source, `/runtime/python-home/${dir}`)
  }
  return args
}

export class Sandbox implements SandboxInstance {
  readonly policy: SandboxPolicy
  private readonly active = new Set<SandboxProcess>()

  constructor(policy: SandboxPolicy) {
    this.policy = policy
  }

  argv(command: readonly string[]): string[] {
    const p = this.policy
    const python = realpathSync(process.env.SINGULARITY_PYTHON ?? '/usr/bin/python3')
    const args = [
      ...BASE_ARGS,
      ...(p.network ? ['--share-net'] : []),
      ...(p.temporaryDirectory ? ['--bind', p.temporaryDirectory, '/tmp'] : ['--tmpfs', '/tmp']),
      '--bind',
      p.work,
      '/work',
      '--ro-bind',
      process.execPath,
      '/runtime/node',
      ...pythonMountArgs(python),
      '--ro-bind',
      helper,
      '/runtime/fs-op.mjs',
      '--chdir',
      '/work',
    ]
    const needsNixStore =
      process.execPath.startsWith('/nix/store/') ||
      python.startsWith('/nix/store/') ||
      (p.readonly ?? []).some((m) => m.source.startsWith('/nix/store/'))
    const mountsNixStoreRoot = (p.readonly ?? []).some((m) => m.target === '/nix/store')
    if (needsNixStore && !mountsNixStoreRoot) {
      args.push('--ro-bind', '/nix/store', '/nix/store')
    }
    for (const { source, target } of p.readonly ?? []) {
      args.push('--ro-bind', source, target)
    }
    for (const { source, target } of p.writable ?? []) {
      args.push('--bind', source, target)
    }
    if (p.network) {
      for (const path of ['/etc/resolv.conf', '/etc/hosts', '/etc/ssl/certs']) {
        if (existsSync(path)) args.push('--ro-bind', realpathSync(path), path)
      }
    }
    const envPath = p.env?.PATH
    const pathEnv = !envPath
      ? '/runtime:/usr/bin:/bin'
      : envPath.split(':').includes('/runtime')
        ? envPath
        : `/runtime:${envPath}`
    for (const [k, v] of Object.entries({
      HOME: '/work',
      LANG: 'C.UTF-8',
      PYTHONDONTWRITEBYTECODE: '1',
      ...p.env,
      PATH: pathEnv,
    })) {
      args.push('--setenv', k, v)
    }
    return [...args, '--', ...command]
  }

  start(command: readonly string[], options: RunOptions = {}): SandboxProcess {
    this.assertIdle()
    options.signal?.throwIfAborted()
    const started = performance.now()
    const max = options.maxOutputBytes ?? 1024 * 1024
    const child = spawn(process.env.SINGULARITY_BWRAP ?? '/usr/bin/bwrap', this.argv(command), {
      detached: true,
      env: {},
      stdio: ['pipe', 'pipe', 'pipe', 'pipe'],
    })
    const output = { stdout: [] as Buffer[], stderr: [] as Buffer[] }
    let bytes = 0
    let closed = false
    let timedOut = false
    let cancelled = false
    let truncated = false
    let lifetimeEnded = false
    let failure: unknown
    let rejectDone: (error: unknown) => void

    const terminate = () => {
      if (closed || child.pid === undefined) return
      try {
        process.kill(-child.pid, 'SIGKILL')
      } catch (e) {
        if ((e as NodeJS.ErrnoException).code === 'ESRCH') return
        failure = e
        rejectDone(e)
      }
    }
    const abort = () => {
      cancelled = true
      terminate()
    }
    const capture = (ch: 'stdout' | 'stderr', chunk: Buffer) => {
      const accepted = chunk.subarray(0, Math.max(0, max - bytes))
      bytes += chunk.length
      output[ch].push(accepted)
      if (bytes > max) {
        truncated = true
        terminate()
      }
    }
    for (const ch of ['stdout', 'stderr'] as const) {
      child[ch].on('data', (c: Buffer) => {
        capture(ch, c)
      })
    }
    const lifetime = child.stdio[3] as Readable
    lifetime
      .once('end', () => {
        lifetimeEnded = true
      })
      .once('error', (e) => {
        failure = e
      })
      .resume()
    child.stdin.on('error', (e: NodeJS.ErrnoException) => {
      if (e.code !== 'EPIPE') failure = e
    })
    const timer = setTimeout(() => {
      timedOut = true
      terminate()
    }, options.timeoutMs ?? 60_000)

    const handle: SandboxProcess = {
      pid: child.pid,
      cancel: () => {
        abort()
        if (failure) throw toErr(failure)
      },
      done: new Promise<RunResult>((resolve, reject) => {
        rejectDone = reject
        child.once('error', reject).once('close', (code, signal) => {
          closed = true
          clearTimeout(timer)
          options.signal?.removeEventListener('abort', abort)
          if (lifetimeEnded) this.active.delete(handle)
          if (failure) reject(toErr(failure))
          else if (!lifetimeEnded) reject(new Error('Sandbox reaper lifetime was not confirmed'))
          else
            resolve({
              code,
              signal,
              stdout: Buffer.concat(output.stdout).toString('utf8'),
              stderr: Buffer.concat(output.stderr).toString('utf8'),
              timedOut,
              cancelled,
              truncated,
              elapsedMs: performance.now() - started,
              cleanupConfirmed: true,
            })
        })
      }),
    }
    this.active.add(handle)
    options.signal?.addEventListener('abort', abort, { once: true })
    if (options.signal?.aborted) abort()
    child.stdin.end(options.stdin)
    return handle
  }

  async run(command: readonly string[], options: RunOptions = {}): Promise<RunResult> {
    return await this.start(command, options).done
  }

  async file(request: FileRequest, signal?: AbortSignal): Promise<FileResult> {
    this.assertIdle()
    const r = await this.run(['/runtime/node', '/runtime/fs-op.mjs'], {
      stdin: JSON.stringify(request),
      signal,
      maxOutputBytes: 16 * 1024 * 1024,
    })
    if (r.code !== 0 || r.cancelled || r.timedOut || r.truncated)
      throw new Error(`File operation failed: ${r.stderr || JSON.stringify(r)}`)
    return JSON.parse(r.stdout) as FileResult
  }

  assertIdle() {
    if (this.active.size) throw new Error('Active sandbox command must finish before freezing')
  }

  async drain() {
    const handles = [...this.active]
    const failures: unknown[] = []
    for (const h of handles) {
      try {
        h.cancel()
      } catch (e) {
        failures.push(e)
      }
    }
    for (const r of await Promise.allSettled(handles.map((h) => h.done))) {
      if (r.status === 'rejected') failures.push(r.reason)
    }
    if (failures.length) throw new AggregateError(failures, 'Sandbox cleanup was not confirmed')
    this.assertIdle()
  }
}

export const bwrapBackend: SandboxBackend = {
  create: (policy) => new Sandbox(policy),
}

const FILE_DESCS: Record<keyof typeof fileSchemas, string> = {
  read_file: 'Read text by 1-based inclusive lines. Check truncated and endLine before continuing. maxBytes defaults to 32768, maximum 65536. Query large logs with run_command.',
  write_file: 'Write a complete UTF-8 file under /work. Creates parent directories and overwrites by default. Use overwrite=false for create-only.',
  edit_file: 'Replace one literal oldText occurrence in a /work file. Match whitespace exactly. Include nearby lines if the span repeats. Use empty newText to delete it.',
  list_dir: 'List direct entries in a sandbox directory. Open known paths from the assignment directly.',
}

export function sandboxFileTools(sandbox: SandboxInstance) {
  return Object.entries(fileSchemas).map(([op, schema]) =>
    tool(op, FILE_DESCS[op as keyof typeof fileSchemas], schema, async (args, exec) => {
      return await sandbox.file({ operation: op, ...args } as FileRequest, exec.signal)
    }),
  )
}

const RunCommandArgs = z.strictObject({
  argv: z.array(z.string().min(1)).min(1),
  timeoutMs: z.number().int().positive().optional(),
})

export function commandOutputPreview(output: string): string {
  const half = 4_096
  if (output.length <= 2 * half) return output
  return `${output.slice(0, half)}\n[omitted ${String(output.length - 2 * half)} characters]\n${output.slice(-half)}`
}

export function sandboxCommandTool(sandbox: SandboxInstance, maxTimeoutMs: number) {
  return tool(
    'run_command',
    `Execute argv in /work with a maximum timeout of ${String(maxTimeoutMs)} ms. Pass one JSON string per argument. Use ["/bin/sh", "-c", "script"] for shell syntax or ["env", "KEY=value", "command"] for environment settings. Files persist in /work. Keep logs and files needed across calls there. Check exitCode, timedOut, truncated and signal before interpreting test results.`,
    RunCommandArgs,
    async (args, exec) => {
      const r = await sandbox.run(args.argv, {
        timeoutMs: Math.min(args.timeoutMs ?? maxTimeoutMs, maxTimeoutMs),
        signal: exec.signal,
      })
      const stdout = commandOutputPreview(r.stdout)
      const stderr = commandOutputPreview(r.stderr)
      return {
        exitCode: r.code,
        timedOut: r.timedOut,
        truncated: r.truncated || stdout !== r.stdout || stderr !== r.stderr,
        signal: r.signal,
        stdout,
        stderr,
        elapsedMs: Math.round(r.elapsedMs),
      }
    },
  )
}

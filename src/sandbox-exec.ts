import { spawn } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import { lstatSync, realpathSync } from 'node:fs'
import { dirname, posix, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { z } from 'zod'
import type {
  FileRequest, FileResult, RunOptions, RunResult, SandboxBackend, SandboxInstance, SandboxPolicy,
} from './sandbox.ts'
import { toErr } from './store.ts'

export type ExecBridgeOptions = { url: string; token?: string; fetch?: typeof globalThis.fetch }
type VirtualMount = { target: string; source: string; writable: boolean }
type ActiveHandle = { cancel(): void; done: Promise<unknown> }

const helper = fileURLToPath(new URL('./fs-op.mjs', import.meta.url))
const CANCEL_GRACE_MS = 5_000

const bridgeRunResponse = z.strictObject({
  code: z.number().int().nullable(),
  signal: z.string().nullable(),
  stdout: z.string(),
  stderr: z.string(),
  timedOut: z.boolean(),
  cancelled: z.boolean(),
  truncated: z.boolean(),
  elapsedMs: z.number().nonnegative(),
  cleanupConfirmed: z.literal(true),
})

function isWithin(rootReal: string, candidateReal: string): boolean {
  return candidateReal === rootReal || candidateReal.startsWith(rootReal === '/' ? '/' : rootReal + '/')
}

function buildMounts(policy: SandboxPolicy): VirtualMount[] {
  const raw: VirtualMount[] = [
    { target: '/work', source: policy.work, writable: true },
    ...(policy.writable ?? []).map((m) => ({ ...m, writable: true })),
    ...(policy.readonly ?? []).map((m) => ({ ...m, writable: false })),
  ]
  return raw
    .map((m) => ({ ...m, target: posix.normalize(m.target).replace(/\/+$/, '') || '/' }))
    .sort((a, b) => b.target.length - a.target.length)
}

function resolveVirtualPath(rawPath: string, mounts: readonly VirtualMount[], needsWrite: boolean): string {
  if (!rawPath || !rawPath.startsWith('/') || rawPath.includes('\0')) {
    throw new Error(`Virtual path must be a clean absolute POSIX path: ${rawPath}`)
  }
  const mountTargets = new Set(mounts.map((m) => m.target))
  const stack: string[] = []
  let enteredDepth = 0
  for (const seg of rawPath.split('/')) {
    if (!seg || seg === '.') continue
    if (seg === '..') {
      if (!stack.length || (enteredDepth > 0 && stack.length <= enteredDepth)) {
        throw new Error(`Path escapes virtual mount: ${rawPath}`)
      }
      stack.pop()
      continue
    }
    stack.push(seg)
    if (enteredDepth === 0 && mountTargets.has('/' + stack.join('/'))) enteredDepth = stack.length
  }
  const vpath = '/' + stack.join('/')
  const mount = mounts.find((m) => vpath === m.target || vpath.startsWith(m.target === '/' ? '/' : m.target + '/'))
  if (!mount) throw new Error(`Unmapped virtual path: ${rawPath}`)
  if (needsWrite && !mount.writable) throw new Error(`Cannot modify read-only mount ${mount.target}: ${rawPath}`)

  const mountReal = realpathSync(mount.source)
  const rel = posix.relative(mount.target, vpath)
  if (rel.startsWith('..') || posix.isAbsolute(rel)) throw new Error(`Path escapes mount ${mount.target}: ${rawPath}`)
  const hostPath = rel ? resolve(mount.source, rel) : resolve(mount.source)
  if (lstatSync(hostPath, { throwIfNoEntry: false })) {
    if (!isWithin(mountReal, realpathSync(hostPath))) throw new Error(`Symlink target escapes mount ${mount.target}: ${rawPath}`)
  } else {
    let cur = dirname(hostPath)
    while (!lstatSync(cur, { throwIfNoEntry: false })) {
      const parent = dirname(cur)
      if (parent === cur) break
      cur = parent
    }
    if (!isWithin(mountReal, realpathSync(cur))) throw new Error(`Symlink ancestor escapes mount ${mount.target}: ${rawPath}`)
  }
  return hostPath
}

export class ExecBridgeSandbox implements SandboxInstance {
  readonly policy: SandboxPolicy
  private readonly url: string
  private readonly token?: string
  private readonly fetchFn: typeof globalThis.fetch
  private readonly mounts: VirtualMount[]
  private readonly active = new Set<ActiveHandle>()

  constructor(policy: SandboxPolicy, options: ExecBridgeOptions) {
    this.policy = policy
    this.url = options.url.replace(/\/+$/, '')
    this.token = options.token
    this.fetchFn = options.fetch ?? globalThis.fetch
    this.mounts = buildMounts(policy)
  }

  private headers(): Record<string, string> {
    return {
      'content-type': 'application/json',
      ...(this.token ? { authorization: `Bearer ${this.token}` } : {}),
    }
  }

  assertIdle(): void {
    if (this.active.size) throw new Error('Active sandbox command must finish before freezing')
  }

  async drain(): Promise<void> {
    const handles = [...this.active]
    const failures: unknown[] = []
    for (const h of handles) {
      try { h.cancel() } catch (cause) { failures.push(cause) }
    }
    for (const res of await Promise.allSettled(handles.map((h) => h.done))) {
      if (res.status === 'rejected') failures.push(res.reason)
    }
    if (failures.length) throw new AggregateError(failures, 'Sandbox cleanup was not confirmed')
    this.assertIdle()
  }

  async file(request: FileRequest, signal?: AbortSignal): Promise<FileResult> {
    this.assertIdle()
    signal?.throwIfAborted()
    const needsWrite = request.operation === 'write_file' || request.operation === 'edit_file'
    const hostPath = resolveVirtualPath(request.path, this.mounts, needsWrite)
    const child = spawn(process.execPath, [helper], { stdio: ['pipe', 'pipe', 'pipe'] })
    const stdout: Buffer[] = [], stderr: Buffer[] = []
    let cancelled = false
    const cancel = () => {
      cancelled = true
      child.kill('SIGKILL')
    }
    let resolveDone!: (value: FileResult) => void
    let rejectDone!: (reason: unknown) => void
    const done = new Promise<FileResult>((res, rej) => { resolveDone = res; rejectDone = rej })
    const handle: ActiveHandle = { cancel, done }
    this.active.add(handle)
    child.stdout.on('data', (chunk: Buffer) => stdout.push(chunk))
    child.stderr.on('data', (chunk: Buffer) => stderr.push(chunk))
    child.once('error', (cause) => {
      signal?.removeEventListener('abort', cancel)
      this.active.delete(handle)
      rejectDone(cause)
    })
    child.once('close', (code) => {
      signal?.removeEventListener('abort', cancel)
      this.active.delete(handle)
      if (cancelled) { rejectDone(new Error('File operation cancelled')); return }
      if (code !== 0) { rejectDone(new Error(`File operation failed: ${Buffer.concat(stderr).toString('utf8').trim() || `exit ${String(code)}`}`)); return }
      try { resolveDone(JSON.parse(Buffer.concat(stdout).toString('utf8')) as FileResult) } catch (cause) { rejectDone(toErr(cause)) }
    })
    signal?.addEventListener('abort', cancel, { once: true })
    if (signal?.aborted) cancel()
    child.stdin.end(JSON.stringify({ ...request, path: hostPath }))
    return await done
  }

  async run(command: readonly string[], options: RunOptions = {}): Promise<RunResult> {
    this.assertIdle()
    options.signal?.throwIfAborted()
    const execId = randomUUID()
    const timeoutMs = options.timeoutMs ?? 60_000
    const maxOutputBytes = options.maxOutputBytes ?? 1024 * 1024
    const stdin = options.stdin === undefined ? undefined
      : typeof options.stdin === 'string' ? options.stdin : Buffer.from(options.stdin).toString('utf8')

    const reqAbort = new AbortController()
    const cancelState: {
      promise: Promise<void> | null
      graceTimer?: ReturnType<typeof setTimeout>
      timedOut: boolean
      cancelled: boolean
    } = { promise: null, timedOut: false, cancelled: false }
    let finished = false

    const triggerCancel = (reason: 'timeout' | 'abort' | 'drain') => {
      if (finished) return cancelState.promise ?? Promise.resolve()
      if (reason === 'timeout') cancelState.timedOut = true
      else cancelState.cancelled = true
      if (cancelState.promise) return cancelState.promise
      const cancelPromise = Promise.resolve()
        .then(() =>
          this.fetchFn(`${this.url}/cancel`, {
            method: 'POST',
            headers: this.headers(),
            body: JSON.stringify({ execId }),
          }),
        )
        .then((res) => {
          if (!res.ok) throw new Error(`Exec bridge /cancel failed with HTTP ${String(res.status)}`)
          if (!finished && !cancelState.graceTimer) {
            cancelState.graceTimer = setTimeout(() => {
              reqAbort.abort(new Error('Exec bridge /run did not finish after /cancel'))
            }, CANCEL_GRACE_MS)
          }
        })
        .catch((cause: unknown) => {
          reqAbort.abort(toErr(cause))
          throw cause
        })
      void cancelPromise.catch(() => undefined)
      cancelState.promise = cancelPromise
      return cancelPromise
    }

    const onSignalAbort = () => { void triggerCancel('abort') }
    const handle: ActiveHandle = {
      cancel: () => { void triggerCancel('drain') },
      done: Promise.resolve(),
    }
    this.active.add(handle)
    const timer = setTimeout(() => { void triggerCancel('timeout') }, timeoutMs)
    const execute = async (): Promise<RunResult> => {
      try {
        const res = await this.fetchFn(`${this.url}/run`, {
          method: 'POST',
          headers: this.headers(),
          body: JSON.stringify({
            execId, command: [...command], work: this.policy.work,
            readonly: this.policy.readonly ?? [], writable: this.policy.writable ?? [],
            env: this.policy.env ?? {}, network: Boolean(this.policy.network),
            ...(stdin !== undefined ? { stdin } : {}), timeoutMs, maxOutputBytes,
          }),
          signal: reqAbort.signal,
        })
        if (!res.ok) {
          const detail = await res.text().catch(() => '')
          throw new Error(`Exec bridge /run failed with HTTP ${String(res.status)}${detail ? `: ${detail}` : ''}`)
        }
        const parsed = bridgeRunResponse.parse(await res.json())
        if (cancelState.promise) await cancelState.promise
        return {
          ...parsed,
          signal: parsed.signal as NodeJS.Signals | null,
          timedOut: parsed.timedOut || cancelState.timedOut,
          cancelled: (parsed.cancelled && !cancelState.timedOut) || cancelState.cancelled,
        }
      } finally {
        finished = true
        clearTimeout(timer)
        if (cancelState.graceTimer) clearTimeout(cancelState.graceTimer)
        options.signal?.removeEventListener('abort', onSignalAbort)
        this.active.delete(handle)
      }
    }
    options.signal?.addEventListener('abort', onSignalAbort, { once: true })
    if (options.signal?.aborted) onSignalAbort()
    const donePromise = execute()
    handle.done = donePromise
    return await donePromise
  }
}

export function configuredBackend(url = process.env.SINGULARITY_SANDBOX_EXEC_URL) {
  return url ? createExecBridgeBackend({ url, token: process.env.SINGULARITY_SANDBOX_EXEC_TOKEN }) : undefined
}

export function createExecBridgeBackend(options: ExecBridgeOptions): SandboxBackend {
  return { create: (policy) => new ExecBridgeSandbox(policy, options) }
}

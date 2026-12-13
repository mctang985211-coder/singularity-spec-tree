import { AsyncLocalStorage } from 'node:async_hooks'
import { randomUUID } from 'node:crypto'
import { setTimeout as backoff } from 'node:timers/promises'
import type { Context } from '@deepseek-ai/cordis'
import { LlmError, type Message, type StreamChunk } from '@deepseek-ai/dsh-llm'
import { SessionId } from '@deepseek-ai/dsh-session'
import '@deepseek-ai/dsh-token-meter'
import { admitBudget } from './checkpoint.ts'
import type { ModelSpec, RunConfig } from './schema.ts'
import type { Store } from './store.ts'

export { LlmError }

export type SessionOwner = {
  sessionId: string
  runId: string
  nodeId: string
  model: ModelSpec
  config: RunConfig
  runStarted: number
  pauseRoleBudget: () => () => void
}

type Dispatch = SessionOwner & {
  store: Store
  purpose: 'work' | 'compaction'
  reservedTokens: number
  attemptId?: string
  failure?: Error
}

const outgoing = new AsyncLocalStorage<Dispatch>()

function explicitObjectUnions(value: unknown): void {
  if (!value || typeof value !== 'object') return
  const obj = value as Record<string, unknown>
  const union = obj.oneOf ?? obj.anyOf
  if (
    !obj.type &&
    Array.isArray(union) &&
    union.every(
      (e) =>
        e &&
        typeof e === 'object' &&
        ('properties' in e || (e as Record<string, unknown>).type === 'object'),
    )
  ) {
    obj.type = 'object'
  }
  for (const child of Object.values(obj)) explicitObjectUnions(child)
}

export const attributedFetch: typeof fetch = async (input, init) => {
  const cur = outgoing.getStore()
  if (!cur) throw new LlmError('Unowned HTTP request', 'OWNERSHIP')
  const { store, sessionId, runId, nodeId, config, model, reservedTokens } = cur
  const headers = new Headers(input instanceof Request ? input.headers : undefined)
  for (const [k, v] of new Headers(init?.headers)) headers.set(k, v)
  const policy = model.provider === 'singularity-planner-rl' ? config.policy : undefined
  headers.set('x-singularity-run', runId)
  headers.set('x-singularity-node', nodeId)
  headers.set('x-singularity-session', sessionId)
  if (policy) headers.set('x-policy-snapshot-id', policy.snapshotId)

  const source = new Request(input, { ...init, headers })
  for (let retry = 0; ; retry++) {
    const attemptId = randomUUID()
    let request = source.clone()
    request.headers.set('x-singularity-attempt-id', attemptId)
    const body = (await request.clone().json()) as Record<string, unknown>
    if (policy) {
      explicitObjectUnions(body)
      body.singularity = {
        runId,
        nodeId,
        sessionId,
        attempt_id: attemptId,
        policy_snapshot_id: policy.snapshotId,
        batch_id: policy.batchId,
        sample_mode: policy.sampleMode,
        purpose: cur.purpose,
        completion_loss_mask: cur.purpose === 'compaction' ? 0 : 1,
      }
      request = new Request(request, { body: JSON.stringify(body) })
    }

    const requestRef = store.putJson(body)
    try {
      store.transact(() => {
        admitBudget(store, cur, reservedTokens)
        store.db
          .prepare(
            `INSERT INTO requests(id, runId, sessionId, purpose, provider, model, started, reservedTokens, requestRef)
             VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)`,
          )
          .run(
            attemptId,
            runId,
            sessionId,
            cur.purpose,
            model.provider,
            model.model,
            Date.now(),
            reservedTokens,
            requestRef,
          )
      })
      cur.attemptId = attemptId
      const res = await fetch(request)
      const gid = res.headers.get('x-gateway-attempt-id')
      store.db
        .prepare('UPDATE requests SET status=?, gatewayId=? WHERE id=?')
        .run(res.status, gid, attemptId)
      if (!res.ok) {
        store.db.prepare('UPDATE requests SET ended=? WHERE id=?').run(Date.now(), attemptId)
      }
      if (res.status === 400 && model.provider === 'singularity-local' && retry < 2) {
        const backend = /Function tools with reasoning_effort are not supported for ([^\s]+) in \/v1\/chat\/completions/i
          .exec(await res.clone().text())?.[1]
        if (backend && backend.toLowerCase() !== model.model.toLowerCase()) {
          store.db.prepare('UPDATE requests SET error=? WHERE id=?')
            .run(`HTTP 400: gateway reported incompatible backend "${backend}" for "${model.model}"; retrying`, attemptId)
          await res.body?.cancel()
          await backoff(100 * 2 ** retry, undefined, { signal: request.signal })
          continue
        }
      }
      return res
    } catch (error) {
      if (error instanceof LlmError) cur.failure = error
      store.db
        .prepare('UPDATE requests SET error=?, ended=? WHERE id=?')
        .run(String(error), Date.now(), attemptId)
      throw error
    }
  }
}

export class Transport {
  readonly owners = new Map<string, SessionOwner>()
  readonly dispose: () => void

  constructor(ctx: Context, store: Store) {
    const owners = this.owners
    const slots = { active: 0, waiters: new Set<() => void>() }
    this.dispose = ctx.on('llm/stream', async function* (req, next) {
      const owner = owners.get(String(req.sessionId))
      if (!owner) throw new LlmError('Unknown session ownership', 'OWNERSHIP')
      const { model } = owner
      const comp = req.purpose === 'compaction'
      const adapter = await ctx.llm.resolveModelInfo(model.provider, model.model, req.signal)
      const summaryCap = Math.min(8192, adapter.defaultMaxTokens ?? 8192)
      const signal = req.signal

      if (slots.active >= owner.config.concurrency) {
        const resume = owner.pauseRoleBudget()
        try {
          while (slots.active >= owner.config.concurrency) {
            signal?.throwIfAborted()
            await new Promise<void>((resolve) => {
              const wake = () => {
                slots.waiters.delete(wake)
                signal?.removeEventListener('abort', wake)
                resolve()
              }
              slots.waiters.add(wake)
              signal?.addEventListener('abort', wake, { once: true })
            })
          }
        } finally {
          resume()
        }
      }
      signal?.throwIfAborted()
      slots.active++
      try {
        const agent = ctx.agents.get(SessionId(owner.sessionId))
        if (!agent) throw new LlmError('No live agent for token reservation', 'OWNERSHIP')
        const m = ctx.tokenMeter.measure(agent.session)
        const inputTokens = comp
          ? req.messages.reduce((s, msg) => s + ctx.tokenMeter.estimateMessage(msg as Message), 0)
          : Math.ceil(
              Math.max(
                1,
                m.baseline.kind === 'usage' ? m.totalTokens : Math.max(m.totalTokens, m.surfaceTokens),
              ),
            )
        const reservedTokens = inputTokens + (comp ? summaryCap : model.outputTokens)
        if (reservedTokens > model.contextTokens) {
          throw new LlmError('Role context limit exhausted', 'BUDGET')
        }
        const dispatch: Dispatch = {
          ...owner,
          store,
          purpose: comp ? 'compaction' : 'work',
          reservedTokens,
        }
        const it = next()[Symbol.asyncIterator]()
        let total: number | null = null
        let input: number | null = null
        let output: number | null = null
        let terminal = false
        let error: string | null = null
        try {
          for (;;) {
            const row = await outgoing.run(dispatch, () => it.next())
            if (dispatch.failure) throw dispatch.failure
            if (row.done) break
            const chunk: StreamChunk = row.value
            if (chunk.type === 'usage') {
              const u = chunk.usage
              const val =
                u.totalTokens ??
                u.inputTokens +
                  u.outputTokens +
                  (u.cacheReadTokens ?? 0) +
                  (u.cacheWriteTokens ?? 0)
              if (val > 0 && Number.isSafeInteger(val)) {
                total = val
                input = u.inputTokens
                output = u.outputTokens
              }
            }
            if (chunk.type === 'finish') {
              terminal = chunk.reason.kind !== 'error' && chunk.reason.kind !== 'aborted'
              if (!terminal) error = JSON.stringify(chunk.reason)
            }
            yield chunk
          }
        } catch (cause) {
          error = String(dispatch.failure ?? cause)
          throw dispatch.failure ?? cause
        } finally {
          await outgoing.run(dispatch, () => it.return?.())
          if (dispatch.attemptId) {
            store.db
              .prepare(
                'UPDATE requests SET ended=?, inputTokens=?, outputTokens=?, totalTokens=?, error=? WHERE id=?',
              )
              .run(
                Date.now(),
                input,
                output,
                total,
                error ?? (terminal ? null : 'Stream ended without successful finish'),
                dispatch.attemptId,
              )
          }
        }
      } finally {
        slots.active--
        for (const wake of [...slots.waiters]) wake()
      }
    })
  }
}

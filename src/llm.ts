import { randomUUID } from 'node:crypto'
import { readFile } from 'node:fs/promises'
import type { Context } from '@deepseek-ai/cordis'
import type { AgentHandle } from '@deepseek-ai/dsh-agent'
import { createUserMessage, LlmError } from '@deepseek-ai/dsh-llm'
import { ReasoningEffortId } from '@deepseek-ai/dsh-llm/brand'
import { SessionId } from '@deepseek-ai/dsh-session'
import '@deepseek-ai/dsh-session-persistence'
import { ToolArgsError, type ToolDefinition, type ToolRunContext } from '@deepseek-ai/dsh-tools'
import { z } from 'zod'
import { readRunBudget } from './checkpoint.ts'
import { budgetGuidance } from './prompts.ts'
import { startSession, type SessionStart } from './provenance.ts'
import type { ModelSpec, RunConfig, SessionRole } from './schema.ts'
import type { Store } from './store.ts'
import type { SessionOwner, Transport } from './transport.ts'
import { ancestorContext } from './upstream.ts'

export function tool<T>(
  name: string,
  description: string,
  schema: z.ZodType<T>,
  execute: (args: T, exec: ToolRunContext) => unknown,
  isConcurrencySafe = false,
): ToolDefinition {
  return {
    name,
    description,
    isConcurrencySafe: () => isConcurrencySafe,
    parameters: JSON.parse(JSON.stringify(z.toJSONSchema(schema, { io: 'input' }))) as Record<
      string,
      unknown
    >,
    output: { schema: {}, render: (_, value) => [{ type: 'text', text: JSON.stringify(value) }] },
    execute: async (args, exec) => {
      if (typeof args === 'string') {
        let detail = 'Tool arguments must be a JSON object'
        try {
          JSON.parse(args)
        } catch (cause) {
          detail = cause instanceof Error ? cause.message : String(cause)
        }
        throw new ToolArgsError([
          `Malformed JSON in tool arguments (${detail}). Call ${name} again with a corrected JSON object.`,
        ])
      }
      const parsed = schema.safeParse(args)
      if (!parsed.success) throw new ToolArgsError([parsed.error.message])
      return await execute(parsed.data, exec)
    },
  }
}

export type SessionRequest = {
  sessionId: string
  runId: string
  nodeId: string
  role: SessionRole
  model: ModelSpec
  config: RunConfig
  runStarted: number
  prompt: string
  assignment: string
  tools: ToolDefinition[]
  signal: AbortSignal
  beforeDispose?: () => Promise<void>
  mounts?: SessionStart['mounts']
  bindToolCallsUsed?: (reader: () => number) => void
}

export type SessionRunner = (req: SessionRequest) => Promise<{ trace: Buffer | null }>

export class SessionError extends AggregateError {
  readonly trace: Buffer | null
  constructor(errors: unknown[], trace: Buffer | null) {
    super(errors, [...new Set(errors.map(String))].join('; '))
    this.trace = trace
  }
}

export async function runTrackedSession(
  store: Store,
  runner: SessionRunner,
  request: Omit<SessionRequest, 'sessionId'>,
) {
  const { contextTokens, outputTokens, toolCalls, wallMs } = request.model
  let readToolCallsUsed = () => 0
  const snapshot = () => ({
    ...readRunBudget(store, request), roleLimits: { contextTokens, outputTokens, toolCalls, wallMs },
  })
  const staticLimits = {
    budget: request.config.budget,
    roleLimits: { contextTokens, outputTokens, toolCalls, wallMs },
  }
  const inspectBudget = () => {
    const toolCallsUsed = readToolCallsUsed()
    return {
      ...snapshot(),
      roleUsage: {
        toolCallsUsed,
        toolCallsRemaining: Math.max(0, toolCalls - toolCallsUsed),
        toolCallsLimit: toolCalls,
      },
    }
  }
  const { readonly, network } = request.config
  const environment = request.role === 'research' ? '' :
    ancestorContext(store, request.nodeId) +
    `\n\n## Execution environment\n/runtime/python3, /runtime/node, /bin/sh, /bin/bash. Worker network: ${network ? 'enabled' : 'disabled'}. Verifier network: disabled. Read-only external paths: ${JSON.stringify(readonly.map((mount) => mount.target))}`
  const assignment = `${request.assignment}${environment}\n\n## Configured limits\n${JSON.stringify(staticLimits)}\n\n${budgetGuidance}`
  const tools = [
    ...request.tools,
    tool('inspect_budget', 'Read the latest shared run budget, live role tool-call usage, and configured role limits.', z.strictObject({}), inspectBudget, true),
  ]
  const session = {
    id: randomUUID(),
    runId: request.runId,
    nodeId: request.nodeId,
    role: request.role,
    provider: request.model.provider,
    model: request.model.model,
    prompt: request.prompt,
    assignment,
    tools: tools.map(({ name, description, parameters }) => ({ name, description, parameters })),
    started: Date.now(),
  }
  startSession(store, { ...session, traceRef: null, outcome: 'running', error: null, ended: null }, request.mounts)
  try {
    const { trace } = await runner({
      ...request,
      sessionId: session.id,
      assignment,
      tools,
      bindToolCallsUsed: (reader) => {
        readToolCallsUsed = reader
      },
    })
    store.saveSession({
      ...session, traceRef: trace && store.putBlob(trace),
      outcome: 'completed', error: null, ended: Date.now(),
    })
  } catch (cause) {
    const trace = cause instanceof SessionError ? cause.trace : null
    store.saveSession({
      ...session, traceRef: trace && store.putBlob(trace),
      outcome: 'failed', error: String(cause), ended: Date.now(),
    })
    throw cause
  }
}

export function createDshRunner(ctx: Context, transport: Transport): SessionRunner {
  return async (req) => {
    const abort = new AbortController()
    const expire = () => {
      abort.abort(new LlmError('Role wall-time budget exhausted', 'BUDGET'))
    }
    let remaining = req.model.wallMs
    let runningSince = performance.now()
    let timer = setTimeout(expire, remaining)
    const owner: SessionOwner = {
      sessionId: req.sessionId,
      runId: req.runId,
      nodeId: req.nodeId,
      model: req.model,
      config: req.config,
      runStarted: req.runStarted,
      pauseRoleBudget: () => {
        clearTimeout(timer)
        remaining -= performance.now() - runningSince
        if (remaining <= 0) expire()
        return () => {
          runningSince = performance.now()
          timer = setTimeout(expire, Math.max(0, remaining))
        }
      },
    }
    transport.owners.set(req.sessionId, owner)
    const signal = AbortSignal.any([req.signal, abort.signal])
    const errors: unknown[] = []
    let handle: AgentHandle | undefined
    let trace: Buffer | null = null
    const cancel = () => handle?.agent.cancel({ kind: 'hook', reason: String(signal.reason) })
    try {
      signal.throwIfAborted()
      handle = await ctx.agents.create({
        sessionId: SessionId(req.sessionId),
        signal,
        agentOptions: {
          provider: req.model.provider,
          model: req.model.model,
          reasoningEffort: ReasoningEffortId(req.model.effort),
          maxTokens: req.model.outputTokens,
        },
        setup: (base, agent) => {
          base.tools.restrict({ allow: [] })
          for (const def of req.tools) base.tools.register(def)
          base.systemPrompt.section({
            name: 'spec-tree-role',
            order: 290,
            text: req.prompt,
            interpolate: false,
          })
          base.systemPrompt.suppressRuntimeContext()
          base.on('system-prompt/assemble', (a) =>
            Promise.resolve({
              ...a,
              sections: a.sections.filter((s) => s.name === 'spec-tree-role'),
            }),
          )
          base.on('agent/error', ({ error }) => {
            errors.push(error)
            abort.abort(error)
          })
          base.on('session/event', (session, ev) => {
            if (session.id !== agent.session.id || ev.type !== 'turn/end') return
            if (ev.data.reason.kind === 'max-tokens') {
              errors.push(new LlmError('Role output limit exhausted', 'BUDGET'))
            }
            if (ev.data.reason.kind === 'error') {
              errors.push(new LlmError(ev.data.reason.error.message, ev.data.reason.error.code))
            }
          })
          const admitted = new Set<symbol>()
          req.bindToolCallsUsed?.(() => admitted.size)
          base.tools.guard((exec) => {
            if (admitted.has(exec.token)) return
            if (admitted.size < req.model.toolCalls) {
              admitted.add(exec.token)
              return
            }
            const err = new LlmError('Role tool-call budget exhausted', 'BUDGET')
            abort.abort(err)
            return err.message
          })
        },
      })
      signal.addEventListener('abort', cancel, { once: true })
      handle.agent.followup(
        createUserMessage({
          source: { kind: 'user' },
          content: [{ type: 'text', text: req.assignment }],
        }),
      )
      await handle.agent.whenIdle()
      signal.throwIfAborted()
    } catch (error) {
      errors.push(error)
    } finally {
      clearTimeout(timer)
      signal.removeEventListener('abort', cancel)
      transport.owners.delete(req.sessionId)
      for (const cleanup of [req.beforeDispose, () => handle?.dispose()]) {
        try {
          await cleanup?.()
        } catch (error) {
          errors.push(error)
        }
      }
      try {
        const persisted = await ctx.sessionPersistence.stat(SessionId(req.sessionId))
        if (persisted?.location?.kind === 'jsonl') {
          trace = await readFile(persisted.location.path)
        }
      } catch (error) {
        errors.push(error)
      }
    }
    if (errors.length) {
      throw new SessionError(errors, trace)
    }
    return { trace }
  }
}

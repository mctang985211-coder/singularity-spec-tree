import { z } from 'zod'

/** @typedef {{ tool_call_id: string; function_name: string; arguments: Record<string, unknown>; extra?: Record<string, unknown> }} AtifToolCall */
/** @typedef {{ trajectory_id?: string; session_id?: string; trajectory_path?: string; extra?: Record<string, unknown> }} AtifSubagentRef */
/** @typedef {{ source_call_id?: string; content?: string; subagent_trajectory_ref?: AtifSubagentRef[]; extra?: Record<string, unknown> }} AtifObservationResult */
/** @typedef {{ prompt_tokens?: number; completion_tokens?: number; cached_tokens?: number; cost_usd?: number; prompt_token_ids?: number[]; completion_token_ids?: number[]; logprobs?: number[]; extra?: Record<string, unknown> }} AtifMetrics */
/** @typedef {{ step_id: number; timestamp: string; source: 'system' | 'user' | 'agent'; model_name?: string; reasoning_effort?: string | number; message: string; reasoning_content?: string; tool_calls?: AtifToolCall[]; observation?: { results: AtifObservationResult[] }; metrics?: AtifMetrics; is_copied_context?: boolean; llm_call_count?: number; extra?: Record<string, unknown> }} AtifStep */
/** @typedef {{ total_prompt_tokens?: number; total_completion_tokens?: number; total_cached_tokens?: number; total_cost_usd?: number; total_steps?: number; extra?: Record<string, unknown> }} AtifFinalMetrics */
/** @typedef {{ schema_version: 'ATIF-v1.7'; session_id: string; trajectory_id?: string; agent: { name: string; version: string; model_name?: string; tool_definitions?: Record<string, unknown>[]; extra?: Record<string, unknown> }; steps: AtifStep[]; notes?: string; final_metrics?: AtifFinalMetrics; continued_trajectory_ref?: string; extra?: Record<string, unknown>; subagent_trajectories?: AtifTrajectory[] }} AtifTrajectory */

const nonEmpty = z.string().min(1)
const nonNegInt = z.number().int().nonnegative()
const rec = z.record(z.string(), z.unknown())
const isoTimestamp = z.iso.datetime({ offset: true, local: true })
const AGENT_ONLY_FIELDS = /** @type {const} */ (['model_name', 'reasoning_effort', 'reasoning_content', 'tool_calls', 'metrics'])

/** @param {z.RefinementCtx} ctx @param {string} message @param {(string | number)[]} [path] */
const fail = (ctx, message, path) => ctx.addIssue({ code: 'custom', message, ...(path ? { path } : {}) })

/** @param {number | undefined} prompt @param {number | undefined} cached @param {z.RefinementCtx} ctx @param {string} label */
const checkCached = (prompt, cached, ctx, label) => {
  if (prompt !== undefined && cached !== undefined && prompt < cached) fail(ctx, label)
}

const subagentRefSchema = z.strictObject({
  trajectory_id: nonEmpty.optional(),
  session_id: nonEmpty.optional(),
  trajectory_path: nonEmpty.optional(),
  extra: rec.optional(),
}).superRefine((val, ctx) => {
  if (!val.trajectory_id && !val.trajectory_path) fail(ctx, 'SubagentTrajectoryRef must define trajectory_id or trajectory_path')
})

const metricsSchema = z.strictObject({
  prompt_tokens: nonNegInt.optional(),
  completion_tokens: nonNegInt.optional(),
  cached_tokens: nonNegInt.optional(),
  cost_usd: z.number().nonnegative().optional(),
  prompt_token_ids: z.array(z.number().int()).optional(),
  completion_token_ids: z.array(z.number().int()).optional(),
  logprobs: z.array(z.number()).optional(),
  extra: rec.optional(),
}).superRefine((val, ctx) => checkCached(val.prompt_tokens, val.cached_tokens, ctx, 'metrics.prompt_tokens must be >= metrics.cached_tokens'))

const stepSchema = z.strictObject({
  step_id: z.number().int().positive(),
  timestamp: isoTimestamp,
  source: z.enum(['system', 'user', 'agent']),
  model_name: nonEmpty.optional(),
  reasoning_effort: z.union([nonEmpty, z.number()]).optional(),
  message: z.string(),
  reasoning_content: z.string().optional(),
  tool_calls: z.array(z.strictObject({ tool_call_id: nonEmpty, function_name: nonEmpty, arguments: rec, extra: rec.optional() })).optional(),
  observation: z.strictObject({
    results: z.array(z.strictObject({
      source_call_id: nonEmpty.optional(),
      content: z.string().optional(),
      subagent_trajectory_ref: z.array(subagentRefSchema).optional(),
      extra: rec.optional(),
    })),
  }).optional(),
  metrics: metricsSchema.optional(),
  is_copied_context: z.boolean().optional(),
  llm_call_count: nonNegInt.optional(),
  extra: rec.optional(),
}).superRefine((step, ctx) => {
  if (step.source !== 'agent') {
    for (const field of AGENT_ONLY_FIELDS) {
      if (step[field] !== undefined) fail(ctx, `Step field "${field}" is only allowed when source === "agent"`, [field])
    }
  }
  if (step.source === 'agent' && step.llm_call_count === 0) {
    if (step.metrics !== undefined) fail(ctx, 'Step metrics must be omitted when llm_call_count === 0', ['metrics'])
    if (step.reasoning_content !== undefined) fail(ctx, 'Step reasoning_content must be omitted when llm_call_count === 0', ['reasoning_content'])
  }
  const callIds = new Set((step.tool_calls ?? []).map((call) => call.tool_call_id))
  if (step.tool_calls && callIds.size !== step.tool_calls.length) fail(ctx, 'Duplicate tool_call_id within step.tool_calls', ['tool_calls'])
  for (const [idx, result] of (step.observation?.results ?? []).entries()) {
    if (result.source_call_id !== undefined && !callIds.has(result.source_call_id)) {
      fail(ctx, `observation.results[${String(idx)}].source_call_id "${result.source_call_id}" does not match step.tool_calls`, [
        'observation', 'results', idx, 'source_call_id',
      ])
    }
  }
})

const finalMetricsSchema = z.strictObject({
  total_prompt_tokens: nonNegInt.optional(),
  total_completion_tokens: nonNegInt.optional(),
  total_cached_tokens: nonNegInt.optional(),
  total_cost_usd: z.number().nonnegative().optional(),
  total_steps: nonNegInt.optional(),
  extra: rec.optional(),
}).superRefine((val, ctx) => checkCached(val.total_prompt_tokens, val.total_cached_tokens, ctx, 'final_metrics.total_prompt_tokens must be >= final_metrics.total_cached_tokens'))

/** @type {z.ZodType<AtifTrajectory>} */
export const atifTrajectorySchema = z.lazy(() =>
  z.strictObject({
    schema_version: z.literal('ATIF-v1.7'),
    session_id: nonEmpty,
    trajectory_id: nonEmpty.optional(),
    agent: z.strictObject({
      name: nonEmpty,
      version: nonEmpty,
      model_name: nonEmpty.optional(),
      tool_definitions: z.array(rec).optional(),
      extra: rec.optional(),
    }),
    steps: z.array(stepSchema).min(1),
    notes: z.string().optional(),
    final_metrics: finalMetricsSchema.optional(),
    continued_trajectory_ref: nonEmpty.optional(),
    extra: rec.optional(),
    subagent_trajectories: z.array(atifTrajectorySchema).optional(),
  }).superRefine((traj, ctx) => {
    for (const [idx, step] of traj.steps.entries()) {
      if (step.step_id !== idx + 1) fail(ctx, `Expected sequential 1-based step_id ${String(idx + 1)}, got ${String(step.step_id)}`, ['steps', idx, 'step_id'])
    }
    const ids = new Set()
    for (const [idx, sub] of (traj.subagent_trajectories ?? []).entries()) {
      const path = ['subagent_trajectories', idx, 'trajectory_id']
      if (!sub.trajectory_id) { fail(ctx, 'Every entry in subagent_trajectories must have a non-empty trajectory_id', path); continue }
      if (ids.has(sub.trajectory_id)) fail(ctx, `Duplicate trajectory_id "${sub.trajectory_id}" in subagent_trajectories`, path)
      if (traj.trajectory_id && sub.trajectory_id === traj.trajectory_id) fail(ctx, `Subagent trajectory_id "${sub.trajectory_id}" collides with parent trajectory_id`, path)
      ids.add(sub.trajectory_id)
    }
  }),
)

/** @param {unknown} trajectory @returns {AtifTrajectory} */
export function validateAtifTrajectory(trajectory) {
  const parsed = atifTrajectorySchema.parse(trajectory)
  const subagentIds = new Set()
  /** @param {AtifTrajectory} node */
  const collect = (node) => {
    for (const sub of node.subagent_trajectories ?? []) {
      if (sub.trajectory_id) subagentIds.add(sub.trajectory_id)
      collect(sub)
    }
  }
  collect(parsed)
  /** @param {AtifTrajectory} node @param {string} loc */
  const checkRefs = (node, loc) => {
    for (const step of node.steps) {
      for (const res of step.observation?.results ?? []) {
        for (const ref of res.subagent_trajectory_ref ?? []) {
          if (ref.trajectory_id !== undefined && !subagentIds.has(ref.trajectory_id)) {
            throw new Error(`Dangling subagent_trajectory_ref "${ref.trajectory_id}" in ${loc} step ${String(step.step_id)}`)
          }
        }
      }
    }
    for (const [idx, sub] of (node.subagent_trajectories ?? []).entries()) checkRefs(sub, `${loc}.subagent_trajectories[${String(idx)}]`)
  }
  checkRefs(parsed, 'root')
  return parsed
}

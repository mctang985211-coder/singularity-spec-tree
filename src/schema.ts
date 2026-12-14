import { z } from 'zod'

export const shaRef = z.string().regex(/^sha256:[0-9a-f]{64}$/, 'Expected sha256:<64 hex>')

export function relPath(raw: string): string {
  const p = raw.replaceAll('\\', '/').replace(/\/+$/, '')
  if (!p || p === '.' || p.startsWith('/') || p.split('/').some((s) => !s || s === '.' || s === '..'))
    throw new Error(`Invalid relative path: ${raw}`)
  return p
}

export function pathsOverlap(a: string, b: string): boolean {
  const pa = relPath(a)
  const pb = relPath(b)
  return pa === pb || pa.startsWith(pb + '/') || pb.startsWith(pa + '/')
}

export function topologicalWaves(nodes: readonly { key: string; dependsOn: readonly string[] }[]): string[][] {
  const keys = new Set(nodes.map((n) => n.key))
  if (keys.size !== nodes.length) throw new Error('Duplicate child key')
  const indeg = new Map(nodes.map((n) => [n.key, 0]))
  const adj = new Map<string, string[]>(nodes.map((n) => [n.key, []]))
  for (const n of nodes) {
    if (new Set(n.dependsOn).size !== n.dependsOn.length) throw new Error('Duplicate dependency on ' + n.key)
    for (const dep of n.dependsOn) {
      if (!keys.has(dep)) throw new Error(`Unknown sibling dependency "${dep}" on "${n.key}"`)
      if (dep === n.key) throw new Error(`Self-dependency on "${n.key}"`)
      adj.get(dep)?.push(n.key)
      indeg.set(n.key, (indeg.get(n.key) ?? 0) + 1)
    }
  }
  const waves: string[][] = []
  for (let remaining = nodes.length; remaining > 0; ) {
    const ready = [...indeg.entries()].filter(([, d]) => d === 0).map(([k]) => k).sort()
    if (!ready.length) throw new Error('Cyclic dependsOn graph among siblings')
    waves.push(ready)
    for (const k of ready) {
      indeg.delete(k)
      remaining--
      for (const next of adj.get(k) ?? []) indeg.set(next, (indeg.get(next) ?? 1) - 1)
    }
  }
  return waves
}

export function dependencyClosure(
  nodes: readonly { key: string; dependsOn: readonly string[] }[],
  rootKey: string,
): Set<string> {
  const affected = new Set<string>([rootKey])
  let grew = true
  while (grew) {
    grew = false
    for (const node of nodes) {
      if (!affected.has(node.key) && node.dependsOn.some((dep) => affected.has(dep))) {
        affected.add(node.key)
        grew = true
      }
    }
  }
  return affected
}

export const fileSchemas = {
  read_file: z.strictObject({
    path: z.string().min(1),
    startLine: z.number().int().positive().optional(),
    endLine: z.number().int().positive().optional(),
    maxBytes: z.number().int().positive().max(64 * 1024).optional(),
  }),
  write_file: z.strictObject({
    path: z.string().min(1),
    content: z.string(),
    overwrite: z.boolean().optional(),
  }),
  edit_file: z.strictObject({
    path: z.string().min(1),
    oldText: z.string().min(1),
    newText: z.string(),
  }),
  list_dir: z.strictObject({
    path: z.string().min(1),
  }),
} as const

export const modelSpec = z.strictObject({
  provider: z.string().min(1),
  model: z.string().min(1),
  effort: z.enum(['low', 'medium', 'high', 'xhigh', 'max']),
  contextTokens: z.number().int().positive(),
  outputTokens: z.number().int().positive(),
  toolCalls: z.number().int().positive(),
  wallMs: z.number().int().positive(),
})
export type ModelSpec = z.infer<typeof modelSpec>

export const budgetSpec = z.strictObject({
  requests: z.number().int().positive(),
  tokens: z.number().int().positive(),
  wallMs: z.number().int().positive(),
})
export type BudgetSpec = z.infer<typeof budgetSpec>

export const mountSpec = z.strictObject({
  source: z.string().min(1),
  target: z.string().min(1),
})
export type MountSpec = z.infer<typeof mountSpec>

export const policySpec = z.strictObject({
  snapshotId: z.string().min(1),
  batchId: z.string().min(1),
  sampleMode: z.enum(['turn', 'token-stream']).default('turn'),
})
export type PolicySpec = z.infer<typeof policySpec>

export const runConfig = z.strictObject({
  models: z.strictObject({
    planner: modelSpec,
    worker: modelSpec,
    research: modelSpec.optional(),
  }),
  budget: budgetSpec,
  concurrency: z.number().int().positive().default(2),
  maxDepth: z.number().int().nonnegative().default(3),
  maxFanout: z.number().int().min(2).max(8).default(5),
  maxRevisions: z.number().int().nonnegative().default(2),
  maxArtifactBytes: z.number().int().positive().default(64 * 1024 * 1024),
  commandMs: z.number().int().positive().default(60_000),
  verifyTimeoutMs: z.number().int().positive().default(120_000),
  network: z.boolean().default(false),
  readonly: z.array(mountSpec).default([]),
  env: z.record(z.string(), z.string()).default({}),
  policy: policySpec.optional(),
})
export type RunConfig = z.infer<typeof runConfig>

export const verifierSpec = z.strictObject({
  command: z.array(z.string().min(1)).min(1),
  files: z.record(z.string().min(1), z.string()).refine((m) => Object.keys(m).length > 0, {
    message: 'Verifier must include at least one executable file',
  }),
  timeoutMs: z.number().int().positive().default(60_000),
})
export type VerifierSpec = z.infer<typeof verifierSpec>

export const verifierOrigin = z.enum(['root-oracle', 'planner-spec'])
export type VerifierOrigin = z.infer<typeof verifierOrigin>

export const verifierReceipt = z.object({
  passed: z.boolean(),
  exitCode: z.number().int().nullable(),
  timedOut: z.boolean(),
  executionError: z.string().optional(),
  stdout: z.string(),
  stderr: z.string(),
  elapsedMs: z.number().nonnegative(),
  origin: verifierOrigin,
  verifierRef: shaRef,
  candidateRef: shaRef,
  inheritedRefs: z.record(z.string(), shaRef).optional(),
  upstreamRefs: z.record(z.string(), shaRef).optional(),
  reward: z.number().optional(),
  metrics: z.record(z.string(), z.union([z.number(), z.boolean(), z.string()])).optional(),
})
export type VerifierReceipt = z.infer<typeof verifierReceipt>

export const childContract = z.strictObject({
  key: z
    .string()
    .regex(/^[a-z0-9][a-z0-9-]{0,47}$/, 'Child key must be lowercase kebab-case (1-48 chars)'),
  goal: z.string().min(1),
  outputs: z.array(z.string().regex(
    /^(?:[A-Za-z0-9_.+-]+\/)*[A-Za-z0-9_.+-]+$/,
    'Use one slash-separated relative path per output. Put descriptions in goal.',
  )).min(1),
  dependsOn: z.array(z.string().min(1)).default([]),
})
export type ChildContract = z.infer<typeof childContract>

export const partitionDraft = z.strictObject({
  rationale: z.string(),
  interfaceRef: shaRef.nullable(),
  children: z.array(childContract).min(2),
  verifiers: z.array(z.strictObject({
    key: z.string(),
    verification: z.strictObject({ spec: verifierSpec, ref: shaRef }),
  })),
})
export type PartitionDraft = z.infer<typeof partitionDraft>

export const artifactEntry = z.strictObject({
  path: z.string().min(1),
  blob: shaRef,
  mode: z.number().int(),
  bytes: z.number().int().nonnegative(),
})

export const artifactManifest = z.strictObject({
  kind: z.enum(['artifact', 'interface', 'verifier', 'method']),
  outputs: z.array(z.string()),
  files: z.array(artifactEntry),
})
export type ArtifactManifest = z.infer<typeof artifactManifest>

export const methodBundle = z.strictObject({
  planner: z.string().default(''),
  worker: z.string().default(''),
  workerFiles: z.record(z.string(), z.string()).default({}),
})
export type MethodBundle = z.infer<typeof methodBundle>

export const nodeState = z.enum([
  'pending',
  'expanding',
  'expanded',
  'executing',
  'passed',
  'failed',
])
export type NodeState = z.infer<typeof nodeState>

export const taskNode = z.strictObject({
  id: z.string().min(1),
  runId: z.string().min(1),
  parentId: z.string().nullable(),
  depth: z.number().int().nonnegative(),
  key: z.string().min(1),
  goal: z.string().min(1),
  outputs: z.array(z.string().min(1)).min(1),
  dependsOn: z.array(z.string()),
  inputsRef: shaRef,
  interfaceRef: shaRef.nullable(),
  verifier: verifierSpec,
  verifierRef: shaRef,
  verifierOrigin,
  feedback: z.enum(['public', 'private']).default('public'),
  kind: z.enum(['leaf', 'composite']).nullable(),
  state: nodeState,
  revision: z.number().int().nonnegative(),
  children: z.array(z.string()),
  partitionDraft: partitionDraft.optional(),
  partitionFallback: z.strictObject({
    reason: z.enum(['verifier-output-limit', 'request-budget']),
    draftRef: shaRef,
  }).optional(),
  rationale: z.string().nullable(),
  discoveredFacts: z.string().nullable(),
  workerDraftRef: shaRef.optional(),
  privateRejections: z.number().int().nonnegative().optional(),
  pendingConflict: z.strictObject({
    evidence: z.string(),
    suggestedFix: z.string().optional(),
    receiptRef: shaRef.optional(),
    acceptedMutationRef: shaRef.optional(),
  }).optional(),
  repairEvidence: z.string().optional(),
  deliveryRef: shaRef.nullable(),
  receiptRef: shaRef.nullable(),
  handoffNote: z.string().nullable(),
  error: z.string().nullable(),
})
export type TaskNode = z.infer<typeof taskNode>

export function createTaskNode(p: {
  id: string
  runId: string
  parentId: string | null
  depth: number
  key: string
  goal: string
  outputs: readonly string[]
  dependsOn?: readonly string[]
  inputsRef: string
  interfaceRef: string | null
  verifier: VerifierSpec
  verifierRef: string
  verifierOrigin: VerifierOrigin
  feedback: 'public' | 'private'
  privateRejections?: number
}): TaskNode {
  return {
    id: p.id,
    runId: p.runId,
    parentId: p.parentId,
    depth: p.depth,
    key: p.key,
    goal: p.goal,
    outputs: p.outputs.map(relPath),
    dependsOn: [...(p.dependsOn ?? [])],
    inputsRef: p.inputsRef,
    interfaceRef: p.interfaceRef,
    verifier: p.verifier,
    verifierRef: p.verifierRef,
    verifierOrigin: p.verifierOrigin,
    feedback: p.feedback,
    ...(p.privateRejections !== undefined ? { privateRejections: p.privateRejections } : {}),
    kind: null,
    state: 'pending',
    revision: 0,
    children: [],
    rationale: null,
    discoveredFacts: null,
    deliveryRef: null,
    receiptRef: null,
    handoffNote: null,
    error: null,
  }
}

export const sessionRole = z.enum([
  'planner-expand',
  'planner-verifier',
  'planner-repair',
  'worker-leaf',
  'worker-integrate',
  'research',
])
export type SessionRole = z.infer<typeof sessionRole>

export const caseDefinition = z.strictObject({
  name: z.string().min(1),
  goal: z.string().min(1),
  outputs: z.array(z.string().min(1)).min(1),
  feedback: z.enum(['public', 'private']).default('private'),
  inputsDir: z.string().min(1),
  verifier: verifierSpec.omit({ files: true }).extend({ dir: z.string().min(1) }),
  method: methodBundle.default({
    planner: '',
    worker: '',
    workerFiles: {},
  }),
  config: runConfig,
})
export type CaseDefinition = z.infer<typeof caseDefinition>

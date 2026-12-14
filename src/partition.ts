import { ToolArgsError } from '@deepseek-ai/dsh-tools'
import { SessionError } from './llm.ts'
import {
  artifactManifest,
  pathsOverlap,
  relPath,
  topologicalWaves,
  type ArtifactManifest,
  type ChildContract,
  type RunConfig,
  type TaskNode,
} from './schema.ts'
import type { Store } from './store.ts'

export function mergeInterfaces(
  store: Store,
  parentRef: string | null,
  additions: Record<string, string>,
): string | null {
  const entries = Object.entries(additions)
  if (!entries.length) return parentRef
  const files = parentRef ? store.readJson(parentRef, artifactManifest).files : []
  for (const [raw, content] of entries) {
    const path = relPath(raw)
    const overlap = files.find((file) => pathsOverlap(file.path, path))
    if (overlap) {
      throw new Error(
        `Partition interface path "${path}" overlaps shared interface file "${overlap.path}". Omit inherited files from interfaces. Supply only new, non-overlapping paths.`,
      )
    }
    const buf = Buffer.from(content, 'utf8')
    files.push({ path, blob: store.putBlob(buf), mode: 0o644, bytes: buf.length })
  }
  files.sort((a, b) => a.path.localeCompare(b.path))
  return store.putJson({ kind: 'interface', outputs: files.map((f) => f.path), files } satisfies ArtifactManifest)
}

export function validatePartition(children: readonly ChildContract[], maxFanout: number): void {
  if (children.length < 2 || children.length > maxFanout) {
    throw new Error(`Partition requires 2..${String(maxFanout)} children (got ${String(children.length)})`)
  }
  const allOutputs: { key: string; out: string }[] = []
  for (const c of children) {
    for (const raw of c.outputs) {
      const out = relPath(raw)
      const clash = allOutputs.find((prev) => pathsOverlap(prev.out, out))
      if (clash) throw new Error(`Overlapping sibling outputs: "${c.key}:${out}" overlaps "${clash.key}:${clash.out}"`)
      allOutputs.push({ key: c.key, out })
    }
  }
  topologicalWaves(children)
}

// Count only future role starts. A running session may finish in its current
// request. A staged partition has no child nodes yet, so count its outline once.
function pendingStarts(store: Store, node: TaskNode, { maxDepth, concurrency }: RunConfig) {
  let starts = 0
  for (const other of store.listNodes(node.runId)) {
    if (other.id === node.id || other.state === 'passed' || other.state === 'executing') continue
    if (other.partitionDraft) {
      const { children, verifiers } = other.partitionDraft
      // At most one batch of authors can already have sent its requests.
      starts += Math.max(0, children.length - verifiers.length - concurrency)
      starts += children.length * (other.depth + 1 < maxDepth ? 2 : 1) + 1
    } else {
      starts += 1
      if (!other.kind && other.state === 'pending' && other.depth < maxDepth) starts++
    }
  }
  return starts
}

export function partitionCapacity(store: Store, config: RunConfig, node: TaskNode) {
  const otherStarts = pendingStarts(store, node, config)
  // Each child needs an author and a Worker, plus a decision below maxDepth.
  const perAdditionalChild = node.depth + 1 < config.maxDepth ? 3 : 2
  return {
    otherStarts,
    minimumRequestsForTwoChildren: otherStarts + 2 * perAdditionalChild + 1,
    perAdditionalChild,
  }
}

// No child has started and no interface is frozen until activation. A failed
// optional plan can still be executed under the original node contract.
export function recoverStagedPartition(
  store: Store,
  config: RunConfig,
  node: TaskNode,
  failure?: unknown,
): boolean {
  const draft = node.partitionDraft
  if (!draft || node.kind || node.children.length) return false
  const pending = draft.children.length - draft.verifiers.length
  if (failure !== undefined && (!(failure instanceof SessionError) || failure.failureCode !== 'output-limit')) return false
  // On resume the previous session is persisted, including truncation before
  // the author could send a tool call. Ordinary interruptions resume the draft.
  const truncated = pending > 0 && (failure !== undefined || store.db.prepare(`
    SELECT 1 FROM sessions WHERE runId=? AND nodeId=? AND role='planner-verifier'
      AND outcome='failed' AND failureCode='output-limit' LIMIT 1
  `).get(node.runId, node.id))
  const { otherStarts, perAdditionalChild } = partitionCapacity(store, config, node)
  const required = otherStarts + 1 + draft.children.length * (perAdditionalChild - 1) + pending
  const remaining = config.budget.requests - store.runUsage(node.runId).requests
  if (!truncated && required <= remaining) return false
  const reason = truncated ? 'verifier-output-limit' : 'request-budget'
  node.partitionFallback = { reason, draftRef: store.putJson(draft) }
  node.rationale = `Reverted staged partition (${reason}). Original prediction: ${draft.rationale}`
  node.kind = 'leaf'
  node.state = 'expanded'
  delete node.partitionDraft
  store.saveNode(node)
  return true
}

export function checkPartitionCapacity(
  store: Store,
  config: RunConfig,
  node: TaskNode,
  children: number,
  stage: 'request_split' | 'commit_partition',
) {
  const { minimumRequestsForTwoChildren, perAdditionalChild } = partitionCapacity(store, config, node)
  const replanning = stage === 'request_split'
  const required = minimumRequestsForTwoChildren + (children - 2) * perAdditionalChild + Number(replanning)
  const remaining = config.budget.requests - store.runUsage(node.runId).requests
  if (required <= remaining) return
  // A forced replan has no commit_leaf tool. If siblings consumed the minimum
  // in the meantime, stage the outline for direct recovery before any authors start.
  if (!replanning && node.discoveredFacts && remaining < minimumRequestsForTwoChildren) return
  const action = replanning ? 'Continue the current leaf with the existing draft.'
    : node.discoveredFacts ? 'Merge children.' : 'Choose commit_leaf or merge children.'
  throw new ToolArgsError([
    `Partition requires at least ${String(required)} more requests including pending work and integration, only ${String(remaining)} available. ${action}`,
  ])
}

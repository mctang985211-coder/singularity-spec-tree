import { writeFileSync } from 'node:fs'
import { canonicalize } from 'json-canonicalize'
import { hasPrivateOracle, rootEvidence } from './evidence.ts'
import { sessionStarts, type SessionStart } from './provenance.ts'
import { verifierReceipt, type SessionRole, type TaskNode, type VerifierReceipt } from './schema.ts'
import type { Store } from './store.ts'
import {
  complete,
  parseDshTrace,
  parseTrace,
  traceValidity,
  unwrapToolError,
  type ParsedTrace,
  type SftMessage,
  type TraceValidity,
} from './trace.ts'

export { complete, parseDshTrace, traceValidity, unwrapToolError }
export type { SftMessage, TraceValidity }

export type SpecAlignment =
  | 'superseded'
  | 'aligned'
  | 'local-pass-root-fail'
  | 'repaired-aligned'
  | 'failed'

export type ExportedTrajectory = {
  runId: string
  sessionId: string
  nodeId: string
  nodeKey: string
  nodeDepth: number
  nodeKind: TaskNode['kind'] | null
  nodeState: TaskNode['state'] | null
  finalState: TaskNode['state']
  finalKind: TaskNode['kind']
  revision: number | null
  finalRevision: number
  childRevisions: number
  sessionStart: SessionStart | null
  role: SessionRole
  provider: string
  model: string
  rootVerdict: string
  reward?: number
  metrics?: VerifierReceipt['metrics']
  specAlignment: SpecAlignment
  sftEligible: boolean
  tools: unknown[]
  messages: SftMessage[]
}

export function messageIdentity(messages: readonly SftMessage[]) {
  const ids = new Map<string, number>()
  return messages.map((message) => {
    if (message.role === 'tool') return { ...message, tool_call_id: ids.get(message.tool_call_id) }
    if (message.role !== 'assistant' || !message.tool_calls) return message
    return {
      ...message,
      tool_calls: message.tool_calls.map((call) => {
        ids.set(call.id, ids.size)
        const args = call.function.arguments
        let normalized: string | undefined = args
        if (args !== undefined) {
          try {
            normalized = canonicalize(JSON.parse(args))
          } catch {
            normalized = args
          }
        }
        return { ...call, id: ids.get(call.id), function: { ...call.function, arguments: normalized } }
      }),
    }
  })
}

function classifyAlignment(rootVerdict: string, node: TaskNode): SpecAlignment {
  if (rootVerdict === 'pass' && node.state === 'passed') {
    return node.revision > 0 ? 'repaired-aligned' : 'aligned'
  }
  if (rootVerdict === 'fail' && node.depth > 0 && node.state === 'passed') {
    return 'local-pass-root-fail'
  }
  return 'failed'
}

export function submittedDelivery(messages: readonly SftMessage[], node: TaskNode): boolean {
  const submits = new Set<string>()
  for (const message of messages) {
    if (message.role === 'assistant') {
      for (const call of message.tool_calls ?? []) {
        if (call.function.name === 'submit') submits.add(call.id)
      }
    }
    if (message.role !== 'tool' || !submits.delete(message.tool_call_id)) continue
    let result: unknown
    try {
      result = JSON.parse(message.content)
    } catch {
      continue
    }
    if (!result || typeof result !== 'object' || !('submitted' in result) || result.submitted !== true) {
      continue
    }
    if (!node.deliveryRef || !('deliveryRef' in result) || result.deliveryRef !== node.deliveryRef) {
      continue
    }
    const receiptMatches = node.feedback === 'private'
      ? !('receiptRef' in result)
      : 'receiptRef' in result && result.receiptRef === node.receiptRef
    if (receiptMatches) return true
  }
  return false
}

function acceptedDecision(
  role: SessionRole,
  node: TaskNode,
  nodes: ReadonlyMap<string, TaskNode>,
  messages: readonly SftMessage[],
): string | undefined {
  if (role === 'worker-leaf' || role === 'worker-integrate') {
    const expected = node.kind === 'leaf' ? 'worker-leaf' : 'worker-integrate'
    return role === expected && submittedDelivery(messages, node) ? `${role}:${node.id}` : undefined
  }
  const calls = new Map<string, string>()
  for (const message of messages) {
    if (message.role === 'assistant') {
      for (const call of message.tool_calls ?? []) calls.set(call.id, call.function.name)
    }
    if (message.role !== 'tool') continue
    const call = calls.get(message.tool_call_id)
    let result: unknown
    try {
      result = JSON.parse(message.content)
    } catch {
      continue
    }
    if (!result || typeof result !== 'object') continue
    if (role === 'planner-expand') {
      if (call === 'commit_leaf' && 'committed' in result && result.committed === 'leaf' && node.kind === 'leaf') {
        return `${role}:${node.id}`
      }
      if (
        call === 'commit_partition' &&
        node.kind === 'composite' &&
        'proposed' in result &&
        result.proposed === 'partition'
      ) {
        return `${role}:${node.id}`
      }
    } else if (role === 'planner-verifier' && call === 'commit_verifier' && 'committed' in result) {
      const key = result.committed
      const child = node.children.map((id) => nodes.get(id)).find((c) => c?.key === key)
      if (child?.state === 'passed' && child.revision === 0) return `${role}:${child.id}`
    } else if (role === 'planner-repair' && call === 'commit_repair' && 'repaired' in result && 'revision' in result) {
      const key = result.repaired
      const child = node.children.map((id) => nodes.get(id)).find((c) => c?.key === key)
      if (child?.state === 'passed' && child.revision === result.revision) return `${role}:${child.id}`
    }
  }
  return undefined
}

function matchesWorkerStart(
  start: SessionStart | undefined,
  node: TaskNode,
  nodes: ReadonlyMap<string, TaskNode>,
): boolean {
  if (!start) return node.parentId === null
  if (start.revision !== node.revision || start.verifierRef !== node.verifierRef || start.kind !== node.kind) {
    return false
  }
  for (const mount of start.mounts ?? []) {
    const current = nodes.get(mount.id)
    if (
      current?.revision !== mount.revision ||
      current.deliveryRef !== mount.deliveryRef ||
      current.receiptRef !== mount.receiptRef
    ) {
      return false
    }
  }
  return true
}

export function exportRunTrajectories(
  store: Store,
  runId: string,
  options: { eligibleOnly?: boolean; traces?: ReadonlyMap<string, ParsedTrace> } = {},
): ExportedTrajectory[] {
  const run = store.getRun(runId)
  const nodes = new Map(store.listNodes(runId).map((n) => [n.id, n]))
  const root = run.rootNodeId ? nodes.get(run.rootNodeId) : null
  const judged = run.verdict === 'pass' || run.verdict === 'fail'
  const independent = root && hasPrivateOracle(root)
  const rootReceipt =
    judged && (!root || independent)
      ? rootEvidence(store, runId).receipt
      : root?.receiptRef
        ? store.readJson(root.receiptRef, verifierReceipt)
        : null
  if (run.verdict === 'pass' && independent) {
    for (const child of nodes.values()) {
      if (!child.parentId) continue
      if (child.state !== 'passed' || !child.deliveryRef || !child.receiptRef) {
        throw new Error('Missing verified child: ' + child.id)
      }
      const receipt = store.readJson(child.receiptRef, verifierReceipt)
      if (
        !receipt.passed ||
        receipt.exitCode !== 0 ||
        receipt.executionError ||
        receipt.timedOut ||
        receipt.origin !== 'planner-spec' ||
        receipt.candidateRef !== child.deliveryRef ||
        receipt.verifierRef !== child.verifierRef
      ) {
        throw new Error('Invalid child receipt: ' + child.id)
      }
    }
  }
  const sessions = store.listSessions(runId)
  const starts = sessionStarts(store, runId)
  const rows: ExportedTrajectory[] = []
  const attributed = new Set<string>()

  for (const s of [...sessions].reverse()) {
    const node = nodes.get(s.nodeId)
    if (!node) continue
    const trace =
      options.traces?.get(s.id) ?? parseTrace(s.traceRef ? store.readBlob(s.traceRef).toString('utf8') : '')
    const messages = trace.messages
    const start = starts.get(s.id)
    const currentWorker = !s.role.startsWith('worker-') || matchesWorkerStart(start, node, nodes)
    const specAlignment = currentWorker ? classifyAlignment(run.verdict, node) : 'superseded'
    const decision =
      independent &&
      currentWorker &&
      trace.validity === 'valid' &&
      run.verdict === 'pass' &&
      s.outcome === 'completed' &&
      node.state === 'passed'
        ? acceptedDecision(s.role, node, nodes, messages)
        : undefined
    const sftEligible = decision !== undefined && !attributed.has(decision)
    if (decision) attributed.add(decision)

    if (options.eligibleOnly && !sftEligible) continue

    const childRevisions = node.children.reduce((sum, id) => sum + (nodes.get(id)?.revision ?? 0), 0)
    rows.push({
      runId,
      sessionId: s.id,
      nodeId: node.id,
      nodeKey: node.key,
      nodeDepth: node.depth,
      nodeKind: start?.kind ?? null,
      nodeState: start?.state ?? null,
      finalState: node.state,
      finalKind: node.kind,
      revision: start?.revision ?? null,
      finalRevision: node.revision,
      childRevisions,
      sessionStart: start ?? null,
      role: s.role,
      provider: s.provider,
      model: s.model,
      rootVerdict: run.verdict,
      ...(rootReceipt?.reward !== undefined ? { reward: rootReceipt.reward } : {}),
      ...(rootReceipt?.metrics !== undefined ? { metrics: rootReceipt.metrics } : {}),
      specAlignment,
      sftEligible,
      tools: JSON.parse(s.toolsJson) as unknown[],
      messages,
    })
  }
  return rows.reverse()
}

export function writeSftJsonl(
  store: Store,
  runIds: readonly string[],
  outPath: string,
  options: { eligibleOnly?: boolean } = {},
): { total: number; eligible: number; localPassRootFailSessions: number } {
  const all = runIds.flatMap((id) => exportRunTrajectories(store, id, options))
  const content = all.map((r) => JSON.stringify(r)).join('\n') + (all.length ? '\n' : '')
  writeFileSync(outPath, content, 'utf8')
  return {
    total: all.length,
    eligible: all.filter((r) => r.sftEligible).length,
    localPassRootFailSessions: all.filter((r) => r.specAlignment === 'local-pass-root-fail').length,
  }
}

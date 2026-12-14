import { createHash } from 'node:crypto'
import { z } from 'zod'
import { sessionStarts, type SessionStart } from './provenance.ts'
import { artifactManifest, type TaskNode } from './schema.ts'
import type { Store } from './store.ts'
import {
  classifyMessages,
  classifySubmitResult,
  ESCALATION_TOOLS,
  parseTrace,
  type ParsedToolResult,
  type ParsedTrace,
  type SftMessage,
} from './trace.ts'

export type ToolSummary = {
  totalCalls: number
  byTool: Record<string, number>
  argErrors: number
  failedCommands: number
  failedVerifiers: number
  verifierErrors: number
  escalations: string[]
  rejectedEscalations: string[]
}

export function emptyToolSummary(): ToolSummary {
  return {
    totalCalls: 0,
    byTool: {},
    argErrors: 0,
    failedCommands: 0,
    failedVerifiers: 0,
    verifierErrors: 0,
    escalations: [],
    rejectedEscalations: [],
  }
}

export function summarizeSessionTools(input: ParsedTrace | readonly SftMessage[]): ToolSummary {
  const byTool: Record<string, number> = {}
  const escalations: string[] = []
  const rejectedEscalations: string[] = []
  let totalCalls = 0
  let argErrors = 0
  let failedCommands = 0
  let failedVerifiers = 0
  let verifierErrors = 0

  const recordResult = (res: ParsedToolResult) => {
    if (res.toolName === 'submit') {
      const status = res.submitOutcome?.status
      if (status === 'verifier-rejected' || status === 'mutation-accepted' || status === 'private-rejected') {
        failedVerifiers += 1
      } else if (status === 'verifier-error' || status === 'mutation-error') {
        verifierErrors += 1
      } else if (status === 'arg-error') {
        argErrors += 1
      }
      return
    }
    if (res.toolName === 'run_verifier') {
      if (res.parsedJson) {
        if (res.parsedJson.executionError) verifierErrors += 1
        else if (res.parsedJson.passed === false) failedVerifiers += 1
      } else {
        const sub = classifySubmitResult({}, false, res.rawContent, res.isError)
        if (sub.status === 'verifier-rejected' || sub.status === 'mutation-accepted' || sub.status === 'private-rejected') {
          failedVerifiers += 1
        } else if (sub.status === 'verifier-error' || sub.status === 'mutation-error') {
          verifierErrors += 1
        } else {
          argErrors += 1
        }
      }
      return
    }
    if (res.toolName === 'test_verifier') {
      if (res.parsedJson) {
        if (res.parsedJson.executionError) verifierErrors += 1
      } else {
        argErrors += 1
      }
      return
    }
    if (res.toolName === 'run_command') {
      const rec = res.parsedJson
      if (!rec) {
        argErrors += 1
      } else if (
        (typeof rec.exitCode === 'number' && rec.exitCode !== 0) ||
        rec.timedOut === true ||
        Boolean(rec.signal)
      ) {
        failedCommands += 1
      }
      return
    }
    if (ESCALATION_TOOLS.has(res.toolName)) {
      if (res.escalationOutcome?.accepted) {
        if (!escalations.includes(res.toolName)) escalations.push(res.toolName)
      } else {
        if (!rejectedEscalations.includes(res.toolName)) rejectedEscalations.push(res.toolName)
        argErrors += 1
      }
      return
    }
    if (res.isError || !res.parsedJson) argErrors += 1
  }

  if ('events' in input) {
    for (const ev of input.events) {
      if (ev.kind === 'assistant') {
        for (const call of ev.toolCalls) {
          totalCalls += 1
          byTool[call.name] = (byTool[call.name] ?? 0) + 1
        }
        continue
      }
      if (ev.kind !== 'tool-result') continue
      const res = input.toolResults.get(ev.toolCallId)
      if (res) recordResult(res)
      else argErrors += 1
    }
  } else {
    for (const msg of input) {
      if (msg.role !== 'assistant') continue
      for (const call of msg.tool_calls ?? []) {
        totalCalls += 1
        byTool[call.function.name] = (byTool[call.function.name] ?? 0) + 1
      }
    }
    for (const res of classifyMessages(input)) recordResult(res)
  }
  return {
    totalCalls,
    byTool,
    argErrors,
    failedCommands,
    failedVerifiers,
    verifierErrors,
    escalations,
    rejectedEscalations,
  }
}

const readResult = z.object({ text: z.string(), startLine: z.literal(1), truncated: z.literal(false) })
const runCommandArgs = z.object({ argv: z.array(z.string()).min(1) })
const SHELL_MOUNT_PATTERN =
  /(?<![\w.])\/(?:(?:children|upstream)\/[\w.-]+|inherited\/\d+\/[\w.-]+)(?:\/[^\s'"`;|&><)\]]*)?/gu

type DeliveryMount = NonNullable<SessionStart['mounts']>[number]

type DeliveryFileRead = {
  nodeId: string
  sessionId: string
  path: string
  blob: string
  mount: DeliveryMount | undefined
}

type DeliveryShellRead = {
  nodeId: string
  sessionId: string
  path: string
  argv: string[]
  mount: DeliveryMount | undefined
}

function clipArg(arg: string): string {
  return arg.length > 240 ? arg.slice(0, 240) + '...' : arg
}

function extractShellPaths(argv: readonly string[]): string[] {
  const seen = new Set<string>()
  for (const arg of argv) {
    for (const match of arg.matchAll(SHELL_MOUNT_PATTERN)) {
      const cleaned = match[0].replace(/[.,:;]+$/u, '')
      if (cleaned) seen.add(cleaned)
    }
  }
  return [...seen]
}

function deliveryReads(store: Store, runId: string, traces?: ReadonlyMap<string, ParsedTrace>) {
  const starts = sessionStarts(store, runId)
  const reads: DeliveryFileRead[] = []
  const shellReads: DeliveryShellRead[] = []
  for (const session of store.listSessions(runId)) {
    if (!session.traceRef || !session.role.startsWith('worker-')) continue
    const mounts = starts.get(session.id)?.mounts
    const paths = new Map<string, string>()
    const trace = traces?.get(session.id) ?? parseTrace(store.readBlob(session.traceRef).toString('utf8'))
    for (const ev of trace.events) {
      if (ev.kind === 'assistant') {
        for (const call of ev.toolCalls) {
          if (call.malformed) continue
          if (call.name === 'read_file') {
            if (typeof call.args.path === 'string') paths.set(call.id, call.args.path)
          } else if (call.name === 'run_command') {
            const parsed = runCommandArgs.safeParse(call.args)
            if (!parsed.success) continue
            const clippedArgv = parsed.data.argv.map(clipArg)
            for (const path of extractShellPaths(parsed.data.argv)) {
              const mount = mounts?.find((item) => path === item.path || path.startsWith(item.path + '/'))
              if (mounts && !mount) continue
              shellReads.push({ nodeId: session.nodeId, sessionId: session.id, path, argv: clippedArgv, mount })
            }
          }
        }
        continue
      }
      if (ev.kind !== 'tool-result') continue
      const path = paths.get(ev.toolCallId)
      if (!path) continue
      paths.delete(ev.toolCallId)
      if (!ev.parsedJson) continue
      const read = readResult.safeParse(ev.parsedJson)
      if (!read.success || !read.data.text) continue
      const blob = 'sha256:' + createHash('sha256').update(read.data.text).digest('hex')
      const mount = mounts?.find((item) => path.startsWith(item.path + '/'))
      if (mounts && !mount) continue
      reads.push({ nodeId: session.nodeId, sessionId: session.id, path, blob, mount })
    }
  }
  return { reads, shellReads }
}

export function contribution(store: Store, nodes: readonly TaskNode[], traces?: ReadonlyMap<string, ParsedTrace>) {
  const { reads, shellReads: allShellReads } = nodes.length
    ? deliveryReads(store, nodes[0].runId, traces)
    : { reads: [], shellReads: [] }
  const delivered = new Map(
    nodes.map((node) => [
      node.id,
      node.deliveryRef ? store.readJson(node.deliveryRef, artifactManifest).files : [],
    ]),
  )
  const byNode = new Map(nodes.map((node) => [node.id, node]))
  return nodes.flatMap((node) => {
    if (!node.parentId || !node.deliveryRef) return []
    const parent = byNode.get(node.parentId)
    if (!parent) throw new Error('Missing parent for ' + node.id)
    const files = delivered.get(node.id) ?? []
    const merged = delivered.get(parent.id) ?? []
    const inherited = new Set(store.readJson(node.inputsRef, artifactManifest).files.map((file) => file.blob))
    const matches = files.flatMap((file) => {
      if (!file.bytes || inherited.has(file.blob)) return []
      const paths = merged.filter((other) => other.blob === file.blob).map((other) => other.path)
      return paths.length ? [{ from: file.path, to: paths, blob: file.blob }] : []
    })
    const consumers = nodes.filter(
      (other) => other.parentId === node.parentId && other.dependsOn.includes(node.key),
    )
    const fullReads = reads.filter((read) => {
      const source = read.mount
      if (source) {
        return (
          source.id === node.id &&
          source.deliveryRef === node.deliveryRef &&
          source.receiptRef === node.receiptRef &&
          files.some((file) => file.blob === read.blob && read.path === `${source.path}/${file.path}`)
        )
      }
      const mount = read.nodeId === parent.id ? 'children' : 'upstream'
      if (mount === 'upstream' && !consumers.some((consumer) => consumer.id === read.nodeId)) return false
      return files.some((file) => file.blob === read.blob && read.path === `/${mount}/${node.key}/${file.path}`)
    })
    const shellReads = allShellReads.filter((read) => {
      const source = read.mount
      if (source) {
        return (
          source.id === node.id &&
          source.deliveryRef === node.deliveryRef &&
          source.receiptRef === node.receiptRef &&
          (read.path === source.path || read.path.startsWith(source.path + '/'))
        )
      }
      const mount = read.nodeId === parent.id ? 'children' : 'upstream'
      if (mount === 'upstream' && !consumers.some((consumer) => consumer.id === read.nodeId)) return false
      const base = `/${mount}/${node.key}`
      return read.path === base || read.path.startsWith(base + '/')
    })
    const siblingOverlap = nodes.flatMap((other) => {
      if (other.parentId !== node.parentId || other.id === node.id) return []
      const blobs = new Set(delivered.get(other.id)?.map((file) => file.blob))
      const paths = files.filter((file) => file.bytes && !inherited.has(file.blob) && blobs.has(file.blob))
      return paths.length ? [{ nodeId: other.id, paths: paths.map((file) => file.path) }] : []
    })
    return [
      {
        nodeId: node.id,
        parentId: parent.id,
        deliveryRef: node.deliveryRef,
        parentDeliveryRef: parent.deliveryRef,
        declaredConsumers: consumers.map((other) => other.id),
        files: files.length,
        matchingParentFiles: matches,
        fullReads,
        shellReads,
        siblingOverlap,
      },
    ]
  })
}

// Count each session once within its subtree. Integration is local to the partition.
export function partitionFeedback(
  nodes: readonly TaskNode[],
  sessions: ReturnType<Store['sessionUsage']>,
) {
  const costs = new Map<string, ReturnType<typeof total>>()
  function total(rows: typeof sessions) {
    return rows.reduce(
      (sum, row) => ({
        requests: sum.requests + row.requests,
        committedTokens: sum.committedTokens + row.committedTokens,
        unknownRequests: sum.unknownRequests + row.unknownRequests,
      }),
      { requests: 0, committedTokens: 0, unknownRequests: 0 },
    )
  }
  const partitions = []
  const byDepth = [...nodes].sort((a, b) => b.depth - a.depth)
  for (const node of byDepth) {
    const local = sessions.filter((session) => session.nodeId === node.id)
    const subtree = total(local)
    const children = node.children.map((id) => {
      const cost = costs.get(id)
      if (!cost) throw new Error('Missing child costs: ' + id)
      subtree.requests += cost.requests
      subtree.committedTokens += cost.committedTokens
      subtree.unknownRequests += cost.unknownRequests
      return { id, ...cost }
    })
    costs.set(node.id, subtree)
    if (node.kind !== 'composite') continue
    partitions.push({
      nodeId: node.id,
      children,
      subtree,
      planning: total(local.filter((s) => s.role === 'planner-expand' || s.role === 'planner-verifier')),
      repair: total(local.filter((s) => s.role === 'planner-repair')),
      integration: total(local.filter((s) => s.role === 'worker-integrate')),
      childPasses: nodes.filter((child) => child.parentId === node.id && child.state === 'passed').length,
      parentState: node.state,
    })
  }
  return partitions.reverse()
}

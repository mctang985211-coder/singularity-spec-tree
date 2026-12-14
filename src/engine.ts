import { randomUUID } from 'node:crypto'
import { claimRun, reconcileInterruptedRun, releaseRun } from './checkpoint.ts'
import type { SessionRunner } from './llm.ts'
import { authorChildVerifiers, planExpansion, repairChildSpec, type RuntimeDeps } from './planner.ts'
import { bwrapBackend, type SandboxBackend } from './sandbox.ts'
import {
  createTaskNode, dependencyClosure, topologicalWaves, verifierReceipt,
  type MethodBundle, type RunConfig, type SessionRole, type TaskNode, type VerifierReceipt, type VerifierSpec,
} from './schema.ts'
import { toErr, type Store } from './store.ts'
import { inheritedKey } from './upstream.ts'
import { storeVerifierFiles, verifyDelivery } from './verifier.ts'
import { runWorker } from './worker.ts'

export type SpecTreeRunResult = {
  runId: string
  rootNodeId: string
  verdict: 'pass' | 'fail' | 'error'
  rootReceipt: VerifierReceipt | null
  nodes: TaskNode[]
  usage: ReturnType<Store['runUsage']>
  error: string | null
}

type ExecutionContext = {
  runStarted: number
  signal: AbortSignal
  inheritedRefs: Readonly<Record<string, string>>
  reopenableUpstreams?: readonly string[]
  parentSessionId?: string
}

type SubtreeResult =
  | { kind: 'done'; node: TaskNode }
  | { kind: 'reopen-upstream'; fromKey: string; upstreamKey: string; evidence: string; sessionId: string }

export class SpecTreeEngine {
  readonly store: Store
  readonly runner: SessionRunner
  readonly config: RunConfig
  readonly method: MethodBundle
  readonly sandbox: SandboxBackend

  constructor(p: RuntimeDeps) {
    this.store = p.store
    this.runner = p.runner
    this.config = p.config
    this.method = p.method
    this.sandbox = p.sandbox ?? bwrapBackend
  }

  private finishDelivery(node: TaskNode, receiptRef: string): SubtreeResult {
    const receipt = this.store.readJson(receiptRef, verifierReceipt)
    if (
      receipt.candidateRef !== node.deliveryRef ||
      receipt.verifierRef !== node.verifierRef ||
      receipt.origin !== node.verifierOrigin
    ) {
      throw new Error(`Receipt does not match delivery for ${node.key}`)
    }
    node.receiptRef = receiptRef
    node.state = receipt.passed ? 'passed' : 'failed'
    node.error = receipt.executionError
      ? `Verifier execution failed: ${receipt.executionError}`
      : receipt.passed ? null : 'Verifier rejected delivery'
    this.store.saveNode(node)
    return { kind: 'done', node }
  }

  async run(p: {
    name: string; goal: string; outputs: string[]; inputsRef: string
    rootVerifier: VerifierSpec; rootFeedback: 'public' | 'private'; signal?: AbortSignal
  }): Promise<SpecTreeRunResult> {
    const runId = randomUUID()
    const runStarted = Date.now()
    const configRef = this.store.putJson(this.config)
    const methodRef = this.store.putJson(this.method)
    const verifierRef = storeVerifierFiles(this.store, p.rootVerifier)
    const rootNode = createTaskNode({
      id: randomUUID(), runId, parentId: null, depth: 0, key: 'root', goal: p.goal, outputs: p.outputs,
      inputsRef: p.inputsRef, interfaceRef: null, verifier: p.rootVerifier, verifierRef,
      verifierOrigin: 'root-oracle', feedback: p.rootFeedback,
      ...(p.rootFeedback === 'private' ? { privateRejections: 0 } : {}),
    })
    this.store.transact(() => {
      this.store.createRun({ id: runId, name: p.name, configRef, methodRef })
      claimRun(this.store, runId)
      this.store.saveNode(rootNode)
      this.store.setRunRoot(runId, rootNode.id)
    })
    return this.driveRun(runId, rootNode.id, runStarted, p.signal)
  }

  async resume(runId: string, signal?: AbortSignal): Promise<SpecTreeRunResult> {
    const rootNodeId = reconcileInterruptedRun(this.store, runId)
    return this.driveRun(runId, rootNodeId, Date.now(), signal)
  }

  private async driveRun(
    runId: string,
    rootNodeId: string,
    runStarted: number,
    upstreamSignal?: AbortSignal,
  ): Promise<SpecTreeRunResult> {
    const runAbort = new AbortController()
    const wallTimer = setTimeout(() => {
      runAbort.abort(new Error('Tree wall-time budget exhausted'))
    }, this.config.budget.wallMs)
    const signal = upstreamSignal ? AbortSignal.any([upstreamSignal, runAbort.signal]) : runAbort.signal
    let error: string | null = null
    try {
      try {
        await this.executeSubtree(rootNodeId, {}, { runStarted, signal, inheritedRefs: {} })
      } catch (cause) {
        error = String(cause)
        const latest = this.store.getNode(rootNodeId)
        if (latest.state !== 'passed' && latest.state !== 'failed') {
          latest.state = 'failed'
          latest.error = error
          this.store.saveNode(latest)
        }
      }
      const finalRoot = this.store.getNode(rootNodeId)
      const rootReceipt = finalRoot.receiptRef ? this.store.readJson(finalRoot.receiptRef, verifierReceipt) : null
      const executionError = rootReceipt?.executionError ?? (rootReceipt?.timedOut ? 'timeout' : null)
      const terminalPass =
        !executionError && rootReceipt?.passed === true && rootReceipt.candidateRef === finalRoot.deliveryRef
      if (terminalPass && finalRoot.state !== 'passed') {
        finalRoot.state = 'passed'
        finalRoot.error = null
        this.store.saveNode(finalRoot)
      }
      const verdict = terminalPass ? 'pass' : error || !rootReceipt || executionError ? 'error' : 'fail'
      const runError = terminalPass
        ? null
        : error ?? (executionError ? `Root verifier execution failed: ${executionError}` : finalRoot.error)
      this.store.finishRun(runId, verdict, runError)
      return {
        runId, rootNodeId, verdict, rootReceipt,
        nodes: this.store.listNodes(runId), usage: this.store.runUsage(runId), error: runError,
      }
    } finally {
      clearTimeout(wallTimer)
      releaseRun(this.store, runId)
    }
  }

  private latestSessionId(nodeId: string, role: SessionRole): string | undefined {
    const row = this.store.db
      .prepare('SELECT id FROM sessions WHERE nodeId=? AND role=? ORDER BY started DESC, rowid DESC LIMIT 1')
      .get(nodeId, role) as { id: string } | undefined
    return row?.id
  }

  private async expandNode(
    node: TaskNode,
    ctx: { runStarted: number; signal: AbortSignal; parentSessionId?: string },
  ): Promise<string | undefined> {
    ctx.signal.throwIfAborted()
    const expandSessionId = !node.partitionDraft
      ? await planExpansion(this, node, ctx)
      : this.latestSessionId(node.id, 'planner-expand')
    if (node.partitionDraft) {
      await authorChildVerifiers(this, node, node.partitionDraft, {
        ...ctx,
        parentSessionId: expandSessionId ?? ctx.parentSessionId,
      })
    }
    return expandSessionId
  }

  private async settleRestoredRoot(
    node: TaskNode,
    upstreamRefs: Record<string, string>,
    ctx: ExecutionContext,
  ): Promise<SubtreeResult | null> {
    if (node.verifierOrigin !== 'root-oracle' || !node.deliveryRef) return null
    const saved = node.receiptRef ? this.store.readJson(node.receiptRef, verifierReceipt) : null
    const { receipt, receiptRef } =
      node.receiptRef && saved && !saved.executionError
        ? { receipt: saved, receiptRef: node.receiptRef }
        : await verifyDelivery(this, node, node.deliveryRef, { upstreamRefs, inheritedRefs: ctx.inheritedRefs }, ctx.signal)
    if (node.feedback === 'public' || receipt.passed || receipt.executionError) {
      return this.finishDelivery(node, receiptRef)
    }
    // A restored receipt already consumed its attempt; a new verification of an interrupted submission consumes it now.
    if (!saved || saved.executionError) node.privateRejections = (node.privateRejections ?? 0) + 1
    else node.privateRejections = Math.max(node.privateRejections ?? 0, 1)
    if (node.privateRejections > this.config.maxRevisions) return this.finishDelivery(node, receiptRef)
    node.workerDraftRef ??= node.deliveryRef
    node.repairEvidence = 'The private root oracle rejected the restored candidate. Diagnose it against the public requirements.'
    node.deliveryRef = null
    node.receiptRef = null
    node.handoffNote = null
    this.store.saveNode(node)
    return null
  }

  private async executeSubtree(
    nodeId: string,
    upstreamRefs: Record<string, string>,
    ctx: ExecutionContext,
  ): Promise<SubtreeResult> {
    let causeSessionId = ctx.parentSessionId
    let expandSessionId = this.latestSessionId(nodeId, 'planner-expand')
    const childCauses = new Map<string, string>()
    for (;;) {
      ctx.signal.throwIfAborted()
      const node = this.store.getNode(nodeId)
      if (node.state === 'passed') return { kind: 'done', node }
      const restored = await this.settleRestoredRoot(node, upstreamRefs, ctx)
      if (restored) return restored
      if (node.pendingConflict) {
        if (!node.parentId) throw new Error('Root node cannot raise spec_conflict')
        const { evidence, suggestedFix } = node.pendingConflict
        const triggerSessionId =
          causeSessionId ?? this.latestSessionId(node.id, 'worker-leaf') ?? this.latestSessionId(node.id, 'worker-integrate')
        const repaired = await repairChildSpec(this, {
          parentId: node.parentId, childId: node.id, reason: 'spec_conflict',
          evidence, suggestedFix, runStarted: ctx.runStarted, signal: ctx.signal, parentSessionId: triggerSessionId,
        })
        this.store.saveNode(repaired.child)
        causeSessionId = repaired.sessionId
        continue
      }
      if (!node.kind) {
        const expanded = await this.expandNode(node, { ...ctx, parentSessionId: causeSessionId })
        if (expanded) {
          expandSessionId = expanded
          causeSessionId = expanded
        }
      }
      const activeCause = causeSessionId ?? expandSessionId
      const children = node.kind === 'composite'
        ? await this.executeChildren(node, upstreamRefs, { ...ctx, parentSessionId: activeCause }, childCauses)
        : []
      if (!children) continue

      const outcome = await runWorker(this, {
        node, mode: node.kind === 'composite' ? 'integrate' : 'leaf', upstreamRefs,
        inheritedRefs: ctx.inheritedRefs, reopenableUpstreams: ctx.reopenableUpstreams, children,
        ctx: { ...ctx, parentSessionId: activeCause },
      })

      if (outcome.kind === 'spec-conflict') { causeSessionId = outcome.sessionId; continue }
      if (outcome.kind === 'submitted') {
        delete node.workerDraftRef
        node.deliveryRef = outcome.deliveryRef
        node.handoffNote = outcome.handoffNote
        return this.finishDelivery(node, outcome.receiptRef)
      }
      if (node.verifierOrigin === 'root-oracle' && node.deliveryRef) {
        node.deliveryRef = null; node.receiptRef = null; node.handoffNote = null
        this.store.saveNode(node)
      }
      if (outcome.kind === 'reopen-upstream') {
        node.state = 'expanded'; node.deliveryRef = null; node.receiptRef = null
        this.store.saveNode(node)
        return { kind: 'reopen-upstream', fromKey: node.key, upstreamKey: outcome.upstreamKey, evidence: outcome.evidence, sessionId: outcome.sessionId }
      }
      if (outcome.kind === 'request-split') {
        delete node.workerDraftRef
        node.discoveredFacts = `${outcome.diagnostic}\n${outcome.discoveredFacts}`
        node.kind = null; node.state = 'pending'
        this.store.saveNode(node)
        causeSessionId = outcome.sessionId
        continue
      }
      const { repairSessionId, invalidated } = await this.reopenSibling(
        node, children, outcome.childKey, 'reopen_child', outcome.evidence, { ...ctx, parentSessionId: outcome.sessionId },
      )
      for (const key of invalidated) childCauses.set(key, repairSessionId)
    }
  }

  private async executeChildren(
    node: TaskNode,
    upstreamRefs: Record<string, string>,
    ctx: ExecutionContext,
    childCauses: Map<string, string>,
  ): Promise<TaskNode[] | null> {
    const childNodes = node.children.map((id) => this.store.getNode(id))
    const childByKey = new Map(childNodes.map((c) => [c.key, c]))
    topologicalWaves(childNodes)

    const childInheritedRefs = { ...ctx.inheritedRefs }
    for (const [key, ref] of Object.entries(upstreamRefs)) childInheritedRefs[inheritedKey(node.depth, key)] = ref

    const completed = new Map<string, TaskNode>()
    const pending = new Set<string>()
    for (const child of childNodes) {
      if (child.state === 'passed' && child.deliveryRef) completed.set(child.key, child)
      else pending.add(child.key)
    }

    const inFlight = new Map<string, { task: Promise<void>; abort: AbortController }>()
    const abortAll = (reason: Error) => { for (const entry of inFlight.values()) entry.abort.abort(reason) }
    const abortKeys = (keys: ReadonlySet<string>, reason: Error) => {
      for (const [key, entry] of inFlight) if (keys.has(key)) entry.abort.abort(reason)
    }
    const state: {
      reopens: Extract<SubtreeResult, { kind: 'reopen-upstream' }>[]
      failure: Error | null
      failedMsg: string | null
    } = { reopens: [], failure: null, failedMsg: null }
    const aborted = () => state.reopens.length > 0 || state.failure !== null

    const launchReady = () => {
      const ready = [...pending]
        .filter((key) => childByKey.get(key)?.dependsOn.every((dep) => completed.has(dep)) ?? false)
        .sort()
      for (const key of ready) {
        if (aborted() || inFlight.size >= this.config.concurrency) break
        pending.delete(key)
        const child = childByKey.get(key)
        if (!child) throw new Error(`Missing child node: ${key}`)
        const childUpstreams: Record<string, string> = {}
        const reopenableUpstreams: string[] = []
        for (const dep of child.dependsOn) {
          const depNode = completed.get(dep)
          if (!depNode?.deliveryRef) throw new Error(`Missing upstream delivery for ${dep}`)
          childUpstreams[dep] = depNode.deliveryRef
          if (depNode.verifierOrigin === 'planner-spec' && depNode.revision < this.config.maxRevisions) {
            reopenableUpstreams.push(dep)
          }
        }
        const childAbort = new AbortController()
        const task = this.executeSubtree(child.id, childUpstreams, {
          ...ctx, signal: AbortSignal.any([ctx.signal, childAbort.signal]), inheritedRefs: childInheritedRefs,
          reopenableUpstreams, parentSessionId: childCauses.get(child.key) ?? ctx.parentSessionId,
        })
          .then((res) => {
            if (res.kind === 'reopen-upstream') {
              if (!state.failure) {
                if (!state.reopens.some((entry) => entry.upstreamKey === res.upstreamKey)) state.reopens.push(res)
                abortKeys(dependencyClosure(childNodes, res.upstreamKey), new Error(`Sibling "${res.fromKey}" requested upstream reopen`))
              }
              return
            }
            if (res.node.state !== 'passed' || !res.node.deliveryRef) {
              if (!state.failure && !childAbort.signal.aborted) {
                state.failedMsg = `Child "${res.node.key}" failed: ${res.node.error ?? 'unknown error'}`
                state.failure = new Error(state.failedMsg)
                abortAll(state.failure)
              }
              return
            }
            completed.set(res.node.key, res.node)
          })
          .catch((cause: unknown) => {
            if (!state.failure && !childAbort.signal.aborted) {
              state.failure = toErr(cause)
              abortAll(ctx.signal.aborted ? toErr(ctx.signal.reason) : new Error('Parallel sibling failed', { cause: state.failure }))
            }
          })
          .finally(() => { inFlight.delete(key) })
        inFlight.set(key, { task, abort: childAbort })
      }
    }

    try {
      while (pending.size > 0 || inFlight.size > 0) {
        ctx.signal.throwIfAborted()
        if (!aborted()) launchReady()
        if (aborted()) break
        if (inFlight.size === 0) {
          if (pending.size > 0) throw new Error('Deadlocked child dependency graph')
          break
        }
        await Promise.race([...inFlight.values()].map((entry) => entry.task))
      }
    } catch (cause) {
      abortAll(toErr(cause))
      throw cause
    } finally {
      if (inFlight.size > 0) await Promise.allSettled([...inFlight.values()].map((entry) => entry.task))
    }

    if (state.failure) {
      if (state.failedMsg) {
        node.state = 'failed'
        node.error = state.failedMsg
        this.store.saveNode(node)
      }
      throw state.failure
    }
    ctx.signal.throwIfAborted()

    if (state.reopens.length) {
      for (const reopen of state.reopens) {
        ctx.signal.throwIfAborted()
        const currentChildren = node.children.map((id) => this.store.getNode(id))
        const target = currentChildren.find((c) => c.key === reopen.upstreamKey)
        if (!target || target.state !== 'passed') continue
        const { repairSessionId, invalidated } = await this.reopenSibling(
          node, currentChildren, reopen.upstreamKey, 'reopen_upstream',
          `[Reported by downstream sibling "${reopen.fromKey}"]\n${reopen.evidence}`,
          { ...ctx, parentSessionId: reopen.sessionId },
        )
        for (const key of invalidated) childCauses.set(key, repairSessionId)
      }
      return null
    }
    return node.children.map((id) => this.store.getNode(id))
  }

  private async reopenSibling(
    parent: TaskNode,
    children: readonly TaskNode[],
    targetKey: string,
    reason: 'reopen_child' | 'reopen_upstream',
    evidence: string,
    ctx: { runStarted: number; signal: AbortSignal; parentSessionId?: string },
  ): Promise<{ repairSessionId: string; invalidated: Set<string> }> {
    const target = children.find((c) => c.key === targetKey)
    if (!target) throw new Error(`Unknown childKey in ${reason}: ${targetKey}`)
    const { child: repaired, sessionId: repairSessionId } = await repairChildSpec(this, {
      parentId: parent.id, childId: target.id, reason, evidence,
      runStarted: ctx.runStarted, signal: ctx.signal, parentSessionId: ctx.parentSessionId,
    })
    const dirty = dependencyClosure(children, target.key)
    this.store.transact(() => {
      this.store.saveNode(repaired)
      for (const child of children) {
        if (dirty.has(child.key) && child.key !== target.key) this.invalidateSubtree(child.id)
      }
    })
    return { repairSessionId, invalidated: dirty }
  }

  private invalidateSubtree(nodeId: string): void {
    const node = this.store.getNode(nodeId)
    if (!node.workerDraftRef && node.deliveryRef) node.workerDraftRef = node.deliveryRef
    node.state = node.kind ? 'expanded' : 'pending'
    node.deliveryRef = null; node.receiptRef = null; node.handoffNote = null; node.error = null
    delete node.pendingConflict
    this.store.saveNode(node)
    for (const childId of node.children) this.invalidateSubtree(childId)
  }
}

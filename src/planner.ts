import { randomUUID } from 'node:crypto'
import { ToolArgsError, type ToolDefinition } from '@deepseek-ai/dsh-tools'
import { z } from 'zod'
import { checkPartitionCapacity, mergeInterfaces, partitionCapacity, recoverStagedPartition, validatePartition } from './partition.ts'
import { readPlannerFileTool } from './inputs.ts'
import { runTrackedSession, tool, type SessionRunner } from './llm.ts'
import {
  formatPlannerExpandAssignment, formatPlannerRepairAssignment, formatPlannerVerifierAssignment,
  plannerExpandPrompt, plannerRepairPrompt, plannerVerifierPrompt,
} from './prompts.ts'
import {
  artifactManifest, childContract, createTaskNode, verifierSpec,
  type ChildContract, type MethodBundle, type PartitionDraft, type RunConfig, type TaskNode, type VerifierSpec,
} from './schema.ts'
import { toErr, type Store } from './store.ts'
import { checkChildMounts, inheritedPlaceholders, upstreamContracts } from './upstream.ts'
import { admitChildVerifier, applyVerifierRepair, dryRunVerifier, repairVerifierArgs } from './verifier.ts'
import { replayRepair } from './replay.ts'
import type { SandboxBackend } from './sandbox.ts'

export type RuntimeDeps = {
  store: Store
  runner: SessionRunner
  config: RunConfig
  method: MethodBundle
  readonly sandbox?: SandboxBackend
}

const CommitLeafArgs = z.strictObject({ rationale: z.string().min(1) })
const CommitPartitionArgs = z.strictObject({
  rationale: z.string().min(1),
  interfaces: z.record(z.string().min(1), z.string()).default({}),
  children: z.array(childContract).min(2),
})

const TestVerifierArgs = verifierSpec.extend({
  candidateFiles: z.record(z.string().min(1), z.string()).default({}),
})

export async function runParallel<T>(
  tasks: readonly ((signal: AbortSignal) => Promise<T>)[],
  parentSignal: AbortSignal,
): Promise<T[]> {
  const siblings = new AbortController()
  const signal = AbortSignal.any([parentSignal, siblings.signal])
  const running = tasks.map(async (task) => task(signal))
  try {
    return await Promise.all(running)
  } catch (cause) {
    siblings.abort(new Error('Parallel sibling failed', { cause }))
    await Promise.allSettled(running)
    throw cause
  }
}

function activatePartition(
  store: Store,
  node: TaskNode,
  rationale: string,
  childInterfaceRef: string | null,
  children: readonly { contract: ChildContract; verification: { spec: VerifierSpec; ref: string } }[],
): void {
  store.transact(() => {
    node.children = children.map(({ contract, verification }) => {
      const child = createTaskNode({
        id: randomUUID(),
        runId: node.runId,
        parentId: node.id,
        depth: node.depth + 1,
        key: contract.key,
        goal: contract.goal,
        outputs: contract.outputs,
        dependsOn: contract.dependsOn,
        inputsRef: node.inputsRef,
        interfaceRef: childInterfaceRef,
        verifier: verification.spec,
        verifierRef: verification.ref,
        verifierOrigin: 'planner-spec',
        feedback: 'public',
      })
      store.saveNode(child)
      return child.id
    })
    node.kind = 'composite'
    node.state = 'expanded'
    node.rationale = rationale
    delete node.partitionDraft
    store.saveNode(node)
  })
}

export async function planExpansion(
  deps: RuntimeDeps,
  node: TaskNode,
  ctx: { runStarted: number; signal: AbortSignal; parentSessionId?: string },
): Promise<string | undefined> {
  if (node.depth >= deps.config.maxDepth) {
    node.kind = 'leaf'
    node.state = 'expanded'
    node.rationale = 'Reached maxDepth; executing directly as leaf.'
    deps.store.saveNode(node)
    return undefined
  }

  node.state = 'expanding'
  deps.store.saveNode(node)

  const { inlined: inlinedInputs, omitted: omittedInputs } = deps.store.readArtifactTextFiles(node.inputsRef)
  const { inlined: inlinedInterfaces, omitted: omittedInterfaces } = node.interfaceRef
    ? deps.store.readArtifactTextFiles(node.interfaceRef)
    : { inlined: {}, omitted: [] }

  const committed = () => node.kind !== null || node.partitionDraft !== undefined
  const capacity = partitionCapacity(deps.store, deps.config, node)
  // An escalation can be resumed after other branches have used its headroom.
  const remaining = deps.config.budget.requests - deps.store.runUsage(node.runId).requests
  const requireSplit = node.discoveredFacts !== null && remaining > capacity.minimumRequestsForTwoChildren
  const tools: ToolDefinition[] = [
    tool(
      'commit_partition',
      'Commit the smallest independently verifiable DAG. Each child owns disjoint relative outputs. dependsOn names direct sibling producers. interfaces maps only NEW relative paths to shared file contents. Inherited /interface files are automatic.',
      CommitPartitionArgs,
      (outline, exec) => {
        if (committed()) throw new ToolArgsError(['Decision already committed for this node'])
        checkPartitionCapacity(deps.store, deps.config, node, outline.children.length, 'commit_partition')
        let sharedInterfaceRef: string | null
        try {
          validatePartition(outline.children, deps.config.maxFanout)
          const inherited = inheritedPlaceholders(upstreamContracts(deps.store, node, true))
          for (const child of outline.children) checkChildMounts(child, inherited)
          sharedInterfaceRef = mergeInterfaces(deps.store, node.interfaceRef, outline.interfaces)
        } catch (cause) {
          throw new ToolArgsError([toErr(cause).message])
        }
        exec.signal.throwIfAborted()
        node.partitionDraft = {
          rationale: outline.rationale,
          children: outline.children,
          interfaceRef: sharedInterfaceRef,
          verifiers: [],
        }
        deps.store.saveNode(node)
        exec.concludeTurn()
        return { proposed: 'partition', children: outline.children.map((child) => child.key) }
      },
    ),
  ]

  if (!requireSplit) {
    tools.unshift(
      tool(
        'commit_leaf',
        'Assign to one Worker. Explain the cohesive behavior, critical check and why separate verifiers would add little value.',
        CommitLeafArgs,
        (args, exec) => {
          if (committed()) throw new ToolArgsError(['Decision already committed for this node'])
          exec.signal.throwIfAborted()
          node.kind = 'leaf'
          node.state = 'expanded'
          node.rationale = args.rationale
          deps.store.saveNode(node)
          exec.concludeTurn()
          return { committed: 'leaf' }
        },
      ),
    )
  }
  if (omittedInputs.length || omittedInterfaces.length) {
    tools.push(readPlannerFileTool(deps.store, node.inputsRef, node.interfaceRef))
  }

  const { sessionId } = await runTrackedSession(deps.store, deps.runner, {
    runId: node.runId, nodeId: node.id, role: 'planner-expand', parentSessionId: ctx.parentSessionId,
    model: deps.config.models.planner, config: deps.config, prompt: plannerExpandPrompt(requireSplit),
    isComplete: committed, tools, runStarted: ctx.runStarted, signal: ctx.signal,
    assignment: formatPlannerExpandAssignment({
      node, parentGoal: node.parentId === null ? null : deps.store.getNode(node.parentId).goal,
      upstreams: upstreamContracts(deps.store, node), maxDepth: deps.config.maxDepth, maxFanout: deps.config.maxFanout, requireSplit,
      execution: {
        ...capacity, concurrency: deps.config.concurrency,
        workerToolCalls: deps.config.models.worker.toolCalls, workerWallMs: deps.config.models.worker.wallMs,
        workerContextTokens: deps.config.models.worker.contextTokens, verifierOutputTokens: deps.config.models.planner.outputTokens,
      },
      inlinedInputs, omittedInputs, inlinedInterfaces, omittedInterfaces, methodInstructions: deps.method.planner,
    }),
  })

  if (!committed()) throw new Error(`Planner ended without committing leaf or partition on ${node.key}`)
  return sessionId
}

export async function authorChildVerifiers(
  deps: RuntimeDeps,
  node: TaskNode,
  draft: PartitionDraft,
  ctx: { runStarted: number; signal: AbortSignal; parentSessionId?: string },
): Promise<void> {
  if (recoverStagedPartition(deps.store, deps.config, node)) return
  const inputs = deps.store.readArtifactTextFiles(node.inputsRef)
  const inherited = upstreamContracts(deps.store, node, true)
  const placeholders = inheritedPlaceholders(inherited)
  const interfaces = draft.interfaceRef
    ? deps.store.readArtifactTextFiles(draft.interfaceRef)
    : { inlined: {}, omitted: [] }

  const commit = (key: string, verification: { spec: VerifierSpec; ref: string }) => {
    draft.verifiers = deps.store.transact(() => {
      const latest = deps.store.getNode(node.id)
      if (!latest.partitionDraft) throw new Error('Missing staged partition')
      if (latest.partitionDraft.verifiers.some((item) => item.key === key)) {
        throw new ToolArgsError([`Verifier already submitted for "${key}"`])
      }
      latest.partitionDraft.verifiers.push({ key, verification })
      deps.store.saveNode(latest)
      return latest.partitionDraft.verifiers
    })
  }

  const author = async (child: ChildContract, signal: AbortSignal): Promise<void> => {
    const tools: ToolDefinition[] = [
      tool(
        'test_verifier',
        'Dry-run a candidate verifier (same top-level command, files, timeoutMs fields as commit_verifier) in a fresh sandbox against ephemeral candidateFiles (tiny toy witness or known-bad stub, discarded after the run). Does not commit.',
        TestVerifierArgs,
        ({ candidateFiles, ...spec }, exec) =>
          dryRunVerifier(deps, {
            spec,
            candidateFiles,
            inputsRef: node.inputsRef,
            interfaceRef: draft.interfaceRef,
            dependsOn: child.dependsOn,
            inheritedPlaceholders: placeholders,
            signal: exec.signal,
          }),
      ),
      tool('commit_verifier', 'Submit files keyed by relative name and argv invoking a /verifier/ file. Admission checks syntax and invalid outputs. Self-check a valid observation first. Use exit 10 for a deliberate rejection and keep harness errors distinct.', verifierSpec, async (verifier, exec) => {
        if (draft.verifiers.some((item) => item.key === child.key)) {
          throw new ToolArgsError(['Verifier already submitted'])
        }
        const verifierRef = await admitChildVerifier(deps, {
          spec: verifier,
          outputs: child.outputs,
          inputsRef: node.inputsRef,
          interfaceRef: draft.interfaceRef,
          dependsOn: child.dependsOn,
          inheritedPlaceholders: placeholders,
          signal: exec.signal,
          label: 'Verifier sanity check failed',
        })
        exec.signal.throwIfAborted()
        commit(child.key, { spec: verifier, ref: verifierRef })
        exec.concludeTurn()
        return { committed: child.key }
      }),
    ]
    if (inputs.omitted.length || interfaces.omitted.length) {
      tools.push(readPlannerFileTool(deps.store, node.inputsRef, draft.interfaceRef))
    }
    const assignment = formatPlannerVerifierAssignment({
      node,
      draft,
      child,
      inputs,
      interfaces,
      inherited,
      methodInstructions: deps.method.planner,
    })
    await runTrackedSession(deps.store, deps.runner, {
      runId: node.runId,
      nodeId: node.id,
      role: 'planner-verifier',
      target: { childKey: child.key, revision: 0 },
      parentSessionId: ctx.parentSessionId,
      model: deps.config.models.planner,
      config: deps.config,
      prompt: plannerVerifierPrompt,
      isComplete: () => draft.verifiers.some((item) => item.key === child.key),
      assignment,
      tools,
      runStarted: ctx.runStarted,
      signal,
    })
    if (!draft.verifiers.some((item) => item.key === child.key)) {
      throw new Error(`Planner ended without authoring a verifier for ${child.key}`)
    }
  }

  const pending = draft.children.filter((child) => !draft.verifiers.some((item) => item.key === child.key))
  const limit = Math.min(pending.length, deps.config.concurrency)
  let next = 0
  await runParallel(
    Array.from({ length: limit }, () => async (signal) => {
      while (next < pending.length) {
        signal.throwIfAborted()
        await author(pending[next++], signal)
      }
    }),
    ctx.signal,
  ).catch((error: unknown) => {
    ctx.signal.throwIfAborted()
    if (!recoverStagedPartition(deps.store, deps.config, node, error)) throw error
  })
  if (!node.partitionDraft || recoverStagedPartition(deps.store, deps.config, node)) return

  const latestDraft = deps.store.getNode(node.id).partitionDraft
  if (!latestDraft) throw new Error('Missing staged partition')
  const verifiedChildren = latestDraft.children.map((contract) => {
    const record = latestDraft.verifiers.find((item) => item.key === contract.key)
    if (!record) throw new Error(`Missing verification binding for "${contract.key}"`)
    return { contract, verification: record.verification }
  })
  activatePartition(deps.store, node, latestDraft.rationale, latestDraft.interfaceRef, verifiedChildren)
}

export async function repairChildSpec(
  deps: RuntimeDeps,
  p: {
    parentId: string
    childId: string
    reason: 'spec_conflict' | 'reopen_child' | 'reopen_upstream'
    evidence: string
    suggestedFix?: string
    runStarted: number
    signal: AbortSignal
    parentSessionId?: string
  },
): Promise<{ child: TaskNode; sessionId: string }> {
  const parent = deps.store.getNode(p.parentId)
  const child = deps.store.getNode(p.childId)
  if (child.verifierOrigin !== 'planner-spec') throw new Error(`Cannot repair immutable verifier on ${child.key}`)
  if (child.revision >= deps.config.maxRevisions) {
    throw new Error(`Revision limit (${String(deps.config.maxRevisions)}) exhausted on ${child.key}`)
  }
  const upstreams = upstreamContracts(deps.store, child)
  const { inlined: inlinedInterfaces, omitted: omittedInterfaces } = child.interfaceRef
    ? deps.store.readArtifactTextFiles(child.interfaceRef)
    : { inlined: {}, omitted: [] }
  const repaired: {
    value: { verifier: VerifierSpec; verifierRef: string } | null
  } = { value: null }

  const tools: ToolDefinition[] = [
    tool(
      'commit_repair',
      'Apply ordered unique literal edits to existing verifier files. Omit unchanged command and timeout. Admission and replay run before commit. On error retry against the original source.',
      repairVerifierArgs,
      async (args, exec) => {
        if (repaired.value) throw new ToolArgsError(['Repair already committed'])
        const verifier = applyVerifierRepair(child.verifier, args)
        const verifierRef = await admitChildVerifier(deps, {
          spec: verifier,
          outputs: child.outputs,
          inputsRef: child.inputsRef,
          interfaceRef: child.interfaceRef,
          dependsOn: child.dependsOn,
          inheritedPlaceholders: inheritedPlaceholders(upstreams),
          signal: exec.signal,
          label: 'Repaired verifier failed sanity gate',
        })
        const replay = await replayRepair(deps, { ...child, verifier, verifierRef }, exec.signal)
        exec.signal.throwIfAborted()
        repaired.value = { verifier, verifierRef }
        exec.concludeTurn()
        return { repaired: child.key, revision: child.revision + 1, ...replay }
      },
    ),
    readPlannerFileTool(deps.store, child.inputsRef, child.interfaceRef),
  ]

  const { sessionId } = await runTrackedSession(deps.store, deps.runner, {
    runId: parent.runId,
    nodeId: parent.id,
    role: 'planner-repair',
    target: { childKey: child.key, revision: child.revision + 1 },
    parentSessionId: p.parentSessionId,
    model: deps.config.models.planner,
    config: deps.config,
    prompt: plannerRepairPrompt,
    isComplete: () => repaired.value !== null,
    assignment: formatPlannerRepairAssignment({
      parent,
      child,
      upstreams,
      reason: p.reason,
      evidence: p.evidence,
      inputFiles: deps.store.readJson(child.inputsRef, artifactManifest).files.map((f) => f.path),
      suggestedFix: p.suggestedFix,
      inlinedInterfaces,
      omittedInterfaces,
      methodInstructions: deps.method.planner,
    }),
    tools,
    runStarted: p.runStarted,
    signal: p.signal,
  })

  const patch = repaired.value
  if (!patch) throw new Error(`Planner repair ended without commit_repair for ${child.key}`)
  child.repairEvidence = p.evidence
  delete child.pendingConflict
  child.revision += 1
  child.verifier = patch.verifier
  child.verifierRef = patch.verifierRef
  if (!child.workerDraftRef && child.deliveryRef) child.workerDraftRef = child.deliveryRef
  child.deliveryRef = null
  child.receiptRef = null
  child.handoffNote = null
  child.error = null
  child.state = 'expanded'
  return { child, sessionId }
}

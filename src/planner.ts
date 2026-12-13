import { randomUUID } from 'node:crypto'
import { ToolArgsError, type ToolDefinition } from '@deepseek-ai/dsh-tools'
import { z } from 'zod'
import { readPlannerFileTool } from './inputs.ts'
import { runTrackedSession, tool, type SessionRunner } from './llm.ts'
import {
  formatPlannerExpandAssignment,
  formatPlannerRepairAssignment,
  plannerExpandPrompt,
  plannerRepairPrompt,
  plannerVerifierPrompt,
} from './prompts.ts'
import {
  artifactManifest,
  childContract,
  pathsOverlap,
  relPath,
  topologicalWaves,
  verifierSpec,
  type ArtifactManifest,
  type ChildContract,
  type MethodBundle,
  type PartitionDraft,
  type RunConfig,
  type TaskNode,
  type VerifierSpec,
} from './schema.ts'
import { toErr, type Store } from './store.ts'
import { checkChildMounts, inheritedPlaceholders, upstreamContracts } from './upstream.ts'
import { admitChildVerifier, applyVerifierRepair, repairVerifierArgs } from './verifier.ts'
import { replayRepair } from './replay.ts'

export type RuntimeDeps = {
  store: Store
  runner: SessionRunner
  config: RunConfig
  method: MethodBundle
}

const CommitLeafArgs = z.strictObject({ rationale: z.string().min(1) })
const CommitPartitionArgs = z.strictObject({
  rationale: z.string().min(1),
  interfaces: z.record(z.string().min(1), z.string()).default({}),
  children: z.array(childContract).min(2),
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

function mergeInterfaces(store: Store, parentRef: string | null, additions: Record<string, string>): string | null {
  const entries = Object.entries(additions)
  if (!entries.length) return parentRef
  const files = parentRef ? store.readJson(parentRef, artifactManifest).files : []
  for (const [raw, content] of entries) {
    const path = relPath(raw)
    const overlap = files.find((file) => pathsOverlap(file.path, path))
    if (overlap) {
      throw new Error(`Partition interface path "${path}" overlaps shared interface file "${overlap.path}". Omit inherited files from interfaces. Supply only new, non-overlapping paths.`)
    }
    const buf = Buffer.from(content, 'utf8')
    files.push({ path, blob: store.putBlob(buf), mode: 0o644, bytes: buf.length })
  }
  files.sort((a, b) => a.path.localeCompare(b.path))
  return store.putJson({ kind: 'interface', outputs: files.map((f) => f.path), files } satisfies ArtifactManifest)
}

function validatePartition(children: readonly ChildContract[], maxFanout: number): void {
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

function activatePartition(
  store: Store,
  node: TaskNode,
  rationale: string,
  childInterfaceRef: string | null,
  children: readonly { contract: ChildContract; verification: { spec: VerifierSpec; ref: string } }[],
): void {
  store.transact(() => {
    node.children = children.map(({ contract, verification }) => {
      const child: TaskNode = {
        id: randomUUID(),
        runId: node.runId,
        parentId: node.id,
        depth: node.depth + 1,
        key: contract.key,
        goal: contract.goal,
        outputs: contract.outputs.map(relPath),
        dependsOn: [...contract.dependsOn],
        inputsRef: node.inputsRef,
        interfaceRef: childInterfaceRef,
        verifier: verification.spec,
        verifierRef: verification.ref,
        verifierOrigin: 'planner-spec',
        feedback: 'public',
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
  ctx: { runStarted: number; signal: AbortSignal },
): Promise<void> {
  if (node.depth >= deps.config.maxDepth) {
    node.kind = 'leaf'
    node.state = 'expanded'
    node.rationale = 'Reached maxDepth; executing directly as leaf.'
    deps.store.saveNode(node)
    return
  }

  node.state = 'expanding'
  deps.store.saveNode(node)

  const { inlined: inlinedInputs, omitted: omittedInputs } = deps.store.readArtifactTextFiles(node.inputsRef)
  const { inlined: inlinedInterfaces, omitted: omittedInterfaces } = node.interfaceRef
    ? deps.store.readArtifactTextFiles(node.interfaceRef)
    : { inlined: {}, omitted: [] }

  const committed = () => node.kind !== null || node.partitionDraft !== undefined
  const tools: ToolDefinition[] = [
    tool(
      'commit_partition',
      'Submit child contracts and DAG. interfaces contains only NEW files. Existing /interface paths are inherited automatically. Use {} when no additions are needed.',
      CommitPartitionArgs,
      (outline, exec) => {
        if (committed()) throw new ToolArgsError(['Decision already committed for this node'])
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

  if (node.discoveredFacts === null) {
    tools.unshift(
      tool(
        'commit_leaf',
        'Stop expanding and assign this Task directly to one autonomous Worker as a deep module.',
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

  await runTrackedSession(deps.store, deps.runner, {
    runId: node.runId,
    nodeId: node.id,
    role: 'planner-expand',
    model: deps.config.models.planner,
    config: deps.config,
    prompt: plannerExpandPrompt,
    assignment: formatPlannerExpandAssignment({
      node,
      parentGoal: node.parentId === null ? null : deps.store.getNode(node.parentId).goal,
      upstreams: upstreamContracts(deps.store, node),
      maxDepth: deps.config.maxDepth,
      maxFanout: deps.config.maxFanout,
      inlinedInputs,
      omittedInputs,
      inlinedInterfaces,
      omittedInterfaces,
      methodInstructions: deps.method.planner,
    }),
    tools,
    runStarted: ctx.runStarted,
    signal: ctx.signal,
  })

  if (!committed()) throw new Error(`Planner ended without committing leaf or partition on ${node.key}`)
}

export async function authorChildVerifiers(
  deps: RuntimeDeps,
  node: TaskNode,
  draft: PartitionDraft,
  ctx: { runStarted: number; signal: AbortSignal },
): Promise<void> {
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
      tool('commit_verifier', 'Submit the black-box verifier for this child.', verifierSpec, async (verifier, exec) => {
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
    const dependencies = draft.children.filter((sibling) => child.dependsOn.includes(sibling.key))
    const assignment = [
      `Parent goal\n${node.goal}`,
      `Child contract\n${JSON.stringify(child, null, 2)}`,
      `Upstream contracts\n${JSON.stringify(dependencies, null, 2)}`,
      `Shared interface files\n${JSON.stringify(interfaces, null, 2)}`,
      `Public inputs\n${JSON.stringify(inputs, null, 2)}`,
    ]
    if (inherited.length) assignment.push(`Inherited upstream contracts\n${JSON.stringify(inherited, null, 2)}`)
    if (deps.method.planner.trim()) assignment.push(`Planner Method\n${deps.method.planner.trim()}`)
    await runTrackedSession(deps.store, deps.runner, {
      runId: node.runId,
      nodeId: node.id,
      role: 'planner-verifier',
      model: deps.config.models.planner,
      config: deps.config,
      prompt: plannerVerifierPrompt,
      assignment: assignment.join('\n\n'),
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
  )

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
  },
): Promise<TaskNode> {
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
      'Apply exact text edits to existing verifier files or descriptions. Omit unchanged command and timeout.',
      repairVerifierArgs,
      async (args, exec) => {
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
        repaired.value = { verifier, verifierRef }
        exec.concludeTurn()
        return { repaired: child.key, revision: child.revision + 1, ...replay }
      },
    ),
    readPlannerFileTool(deps.store, child.inputsRef, child.interfaceRef),
  ]

  await runTrackedSession(deps.store, deps.runner, {
    runId: parent.runId,
    nodeId: parent.id,
    role: 'planner-repair',
    model: deps.config.models.planner,
    config: deps.config,
    prompt: plannerRepairPrompt,
    assignment: formatPlannerRepairAssignment({
      parent,
      child,
      upstreams,
      reason: p.reason,
      evidence: p.evidence,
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
  return child
}

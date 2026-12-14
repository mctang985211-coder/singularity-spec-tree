import { randomUUID } from 'node:crypto'
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { ToolArgsError, type ToolDefinition } from '@deepseek-ai/dsh-tools'
import { z } from 'zod'
import { runTrackedSession, tool } from './llm.ts'
import { checkMutation, mutationSpec } from './mutation.ts'
import { checkPartitionCapacity } from './partition.ts'
import type { RuntimeDeps } from './planner.ts'
import { formatWorkerAssignment, workerPrompt } from './prompts.ts'
import { bwrapBackend, commandOutputPreview, removeSandboxWorkspace, sandboxCommandTool, sandboxFileTools } from './sandbox.ts'
import { relPath, type TaskNode, type VerifierReceipt } from './schema.ts'
import { toErr } from './store.ts'
import { materializeUpstreams, workerMounts } from './upstream.ts'
import { verifyDelivery } from './verifier.ts'

const SubmitArgs = z.strictObject({ handoffNote: z.string().min(1) })
const SpecConflictArgs = z.strictObject({ evidence: z.string().min(1), suggestedFix: z.string().optional() })
const RequestSplitArgs = z.strictObject({ diagnostic: z.string().min(1), discoveredFacts: z.string().min(1) })
const ReopenChildArgs = z.strictObject({ childKey: z.string().min(1), evidence: z.string().min(1) })
const ReopenUpstreamArgs = z.strictObject({ upstreamKey: z.string().min(1), evidence: z.string().min(1) })

export type WorkerOutcome =
  | { kind: 'submitted'; deliveryRef: string; receiptRef: string; handoffNote: string }
  | { kind: 'spec-conflict' }
  | { kind: 'request-split'; diagnostic: string; discoveredFacts: string }
  | { kind: 'reopen-child'; childKey: string; evidence: string }
  | { kind: 'reopen-upstream'; upstreamKey: string; evidence: string }

export async function runWorker(
  deps: RuntimeDeps,
  p: {
    node: TaskNode
    mode: 'leaf' | 'integrate'
    upstreamRefs: Readonly<Record<string, string>>
    inheritedRefs: Readonly<Record<string, string>>
    reopenableUpstreams?: readonly string[]
    children?: TaskNode[]
    ctx: { runStarted: number; signal: AbortSignal; parentSessionId?: string }
  },
): Promise<WorkerOutcome & { sessionId: string }> {
  const { node } = p
  const reopenableChildren = (p.children ?? [])
    .filter((child) => child.revision < deps.config.maxRevisions)
    .map((child) => child.key)
  const publicVerifier = node.feedback === 'public' ? node.verifierRef : null
  let acceptedMutationRef: string | undefined
  const remainingSubmissions = () => Math.max(0, deps.config.maxRevisions + 1 - (node.privateRejections ?? 0))
  node.state = 'executing'
  deps.store.saveNode(node)

  const attemptDir = join(deps.store.root, 'work', `${node.id}-r${String(node.revision)}-${randomUUID().slice(0, 8)}`)
  const dir = (name: string) => join(attemptDir, name)
  const [workDir, tmpDir, inputDir, interfaceDir, partitionInterfaceDir, upstreamDir, inheritedDir, childrenDir, methodDir, verifierDir] = [
    'work', 'tmp', 'input', 'interface', 'partition-interface', 'upstream', 'inherited', 'children', 'method', 'verifier',
  ].map(dir)
  for (const d of [workDir, tmpDir, inputDir, interfaceDir, childrenDir, methodDir, verifierDir]) mkdirSync(d, { recursive: true })
  if (node.workerDraftRef) deps.store.materialize(node.workerDraftRef, workDir)

  const inputManifest = deps.store.materialize(node.inputsRef, inputDir)
  const interfaceManifest = node.interfaceRef ? deps.store.materialize(node.interfaceRef, interfaceDir) : null
  const partitionFiles: string[] = []
  if (p.mode === 'integrate') {
    mkdirSync(partitionInterfaceDir)
    const partitionInterfaceRef = p.children?.[0]?.interfaceRef
    if (partitionInterfaceRef) {
      partitionFiles.push(...deps.store.materialize(partitionInterfaceRef, partitionInterfaceDir).files.map((f) => f.path))
    }
  }
  materializeUpstreams(deps.store, upstreamDir, p.upstreamRefs)
  materializeUpstreams(deps.store, inheritedDir, p.inheritedRefs)
  const mounts = workerMounts(deps.store, node)
  for (const mount of mounts) {
    if (mount.path.startsWith('/children/')) {
      deps.store.materialize(mount.deliveryRef, join(childrenDir, relPath(mount.path.slice('/children/'.length))))
    }
  }
  writeFileSync(join(methodDir, 'METHOD.md'), deps.method.worker + '\n', 'utf8')
  const methodFileNames = Object.keys(deps.method.workerFiles).sort()
  if (methodFileNames.length) deps.store.materialize(deps.store.putTextFiles('method', deps.method.workerFiles, 0o755), methodDir)
  if (publicVerifier) deps.store.materialize(publicVerifier, verifierDir)

  const sandbox = (deps.sandbox ?? bwrapBackend).create({
    work: workDir,
    temporaryDirectory: tmpDir,
    readonly: [
      ...deps.config.readonly,
      { source: inputDir, target: '/input' },
      { source: interfaceDir, target: '/interface' },
      { source: upstreamDir, target: '/upstream' },
      { source: inheritedDir, target: '/inherited' },
      { source: methodDir, target: '/method' },
      ...(p.mode === 'integrate' ? [
        { source: childrenDir, target: '/children' },
        { source: partitionInterfaceDir, target: '/partition-interface' },
      ] : []),
      ...(publicVerifier ? [{ source: verifierDir, target: '/verifier' }] : []),
    ],
    env: deps.config.env,
    network: deps.config.network,
  })

  const outcome: { value: WorkerOutcome | null } = { value: null }
  let retryPrivateRejection = false
  let lastVerified: { candidateRef: string; receipt: VerifierReceipt; receiptRef: string } | null = null

  const captureCandidate = () => {
    try {
      sandbox.assertIdle()
      return deps.store.captureDirectory(workDir, node.outputs, deps.config.maxArtifactBytes)
    } catch (cause) {
      throw new ToolArgsError([toErr(cause).message])
    }
  }

  const saveDraft = (signal: AbortSignal) => {
    try {
      sandbox.assertIdle()
      signal.throwIfAborted()
      node.workerDraftRef = deps.store.captureEntireDirectory(workDir, deps.config.maxArtifactBytes)
      deps.store.saveNode(node)
      return node.workerDraftRef
    } catch (cause) {
      signal.throwIfAborted()
      throw new ToolArgsError([`Could not save the repair draft: ${toErr(cause).message}`])
    }
  }

  const tools: ToolDefinition[] = [
    ...sandboxFileTools(sandbox),
    sandboxCommandTool(sandbox, deps.config.commandMs),
    tool(
      'submit',
      node.verifierOrigin === 'planner-spec'
        ? 'Freeze /work outputs. Reuse an identical passing check, then test a semantic near miss. mutation.path is a delivered relative file, replacement is a distinct basename in /work, violation gives an input and wrong result.'
        : node.feedback === 'private'
          ? `Submit /work outputs for private acceptance. Remaining submissions: ${String(remainingSubmissions())}. Use attemptsRemaining after a rejection.`
          : 'Freeze /work outputs and run the public check. Correct any failures before resubmitting.',
      node.verifierOrigin === 'planner-spec'
        ? SubmitArgs.extend({ mutation: mutationSpec })
        : SubmitArgs,
      async (args, exec) => {
        if (node.feedback === 'private' && remainingSubmissions() === 0) {
          throw new ToolArgsError(['Private verification limit reached.'])
        }
        const candidateRef = captureCandidate()

        if (node.feedback === 'private') {
          exec.signal.throwIfAborted()
          node.deliveryRef = candidateRef
          node.receiptRef = null
          node.handoffNote = args.handoffNote
          delete node.workerDraftRef
          deps.store.saveNode(node)
          const { receipt, receiptRef } = await verifyDelivery(deps, node, candidateRef, p, exec.signal)
          exec.signal.throwIfAborted()
          if (!receipt.passed && !receipt.executionError) {
            node.privateRejections = (node.privateRejections ?? 0) + 1
          }
          const attemptsRemaining = remainingSubmissions()
          outcome.value = {
            kind: 'submitted',
            deliveryRef: candidateRef,
            receiptRef,
            handoffNote: args.handoffNote,
          }
          node.receiptRef = receiptRef
          deps.store.saveNode(node)
          retryPrivateRejection = !receipt.passed && !receipt.executionError && attemptsRemaining > 0
          if (retryPrivateRejection) {
            return { submitted: false, status: 'private-rejected', passed: false, attemptsRemaining, feedback: 'The private root oracle rejected this candidate. Diagnose it against the public requirements and submit a corrected candidate.' }
          }
          exec.concludeTurn()
          if (receipt.passed) return { submitted: true, status: 'submitted', deliveryRef: candidateRef, passed: true }
          if (receipt.executionError) {
            return { submitted: false, status: 'verifier-error', passed: false, attemptsRemaining: 0, feedback: 'The private root oracle could not complete verification.' }
          }
          return { submitted: true, status: 'private-rejected', deliveryRef: candidateRef, passed: false, attemptsRemaining: 0, feedback: 'The private root oracle rejected this candidate and no revision attempts remain.' }
        }

        const reused =
          lastVerified && lastVerified.candidateRef === candidateRef && lastVerified.receipt.passed
            ? lastVerified
            : null
        const { receipt, receiptRef } = reused ?? (await verifyDelivery(deps, node, candidateRef, p, exec.signal))
        exec.signal.throwIfAborted()
        if (!reused) acceptedMutationRef = undefined
        lastVerified = { candidateRef, receipt, receiptRef }

        if (!receipt.passed) {
          acceptedMutationRef = undefined
          const execDetail = receipt.executionError ? ` (${receipt.executionError})` : ''
          const advice = actions.length ? ' Available escalations for demonstrated defects: ' + actions.join(', ') + '.' : ''
          return {
            submitted: false,
            status: receipt.executionError ? 'verifier-error' : 'verifier-rejected',
            passed: false,
            receiptRef,
            exitCode: receipt.exitCode,
            timedOut: receipt.timedOut,
            executionError: receipt.executionError ?? null,
            stdout: commandOutputPreview(receipt.stdout),
            stderr: commandOutputPreview(receipt.stderr),
            ...(actions.length ? { availableEscalations: actions } : {}),
            feedback: `Spec Verifier failed (exit=${String(receipt.exitCode)}, timedOut=${String(receipt.timedOut)})${execDetail}. Inspect the diagnostic and retry after correcting the cause.${advice}`,
          }
        }

        const mutation = 'mutation' in args
          ? await checkMutation(deps, node, p, workDir, candidateRef, receiptRef, mutationSpec.parse(args.mutation), exec.signal)
          : null
        if (mutation?.status === 'error') {
          acceptedMutationRef = undefined
          return {
            submitted: false,
            status: 'mutation-error',
            passed: false,
            receiptRef,
            mutation,
            feedback: `Mutation verifier execution error: ${mutation.executionError}. Inspect the verifier or mutation and retry.`,
          }
        }
        if (mutation?.status === 'accepted') {
          acceptedMutationRef = mutation.mutantReceiptRef
          return {
            submitted: false,
            status: 'mutation-accepted',
            passed: false,
            receiptRef,
            mutation,
            ...(available.has('report_spec_conflict') ? { nextAction: 'report_spec_conflict' } : {}),
            feedback: 'Verifier accepted the mutation. ' + (available.has('report_spec_conflict')
              ? 'Report a genuine gap via report_spec_conflict.'
              : 'Repair limit reached. Test a mutation violating an explicitly enforced contract rule, or verify your implementation against the public contract.'),
          }
        }
        acceptedMutationRef = undefined

        outcome.value = { kind: 'submitted', deliveryRef: candidateRef, receiptRef, handoffNote: args.handoffNote }
        exec.concludeTurn()
        return { submitted: true, status: 'submitted', deliveryRef: candidateRef, passed: true, receiptRef, mutation }
      },
    ),
  ]

  if (publicVerifier) {
    tools.push(
      tool(
        'run_verifier',
        'Check current outputs in a fresh verifier sandbox. Inspect executionError before interpreting a rejection. On pass prepare the required submission without rerunning unchanged checks.',
        z.strictObject({}),
        async (_args, exec) => {
          const candidateRef = captureCandidate()
          const { receipt, receiptRef } = await verifyDelivery(deps, node, candidateRef, p, exec.signal)
          exec.signal.throwIfAborted()
          acceptedMutationRef = undefined
          lastVerified = { candidateRef, receipt, receiptRef }
          return {
            passed: receipt.passed,
            exitCode: receipt.exitCode,
            timedOut: receipt.timedOut,
            executionError: receipt.executionError ?? null,
            stdout: commandOutputPreview(receipt.stdout),
            stderr: commandOutputPreview(receipt.stderr),
            elapsedMs: receipt.elapsedMs,
            ...(receipt.passed ? { nextAction: 'Submit the unchanged candidate with the evidence required by submit.' } : {}),
          }
        },
      ),
    )
  }

  if (node.verifierOrigin === 'planner-spec' && node.revision < deps.config.maxRevisions) {
    tools.push(
      tool(
        'report_spec_conflict',
        'Save the draft and request local checker repair. Identify the published rule, exact input, expected and observed result. For a missed mutation escalate immediately so both candidates can be replayed.',
        SpecConflictArgs,
        (args, exec) => {
          const receiptRef = lastVerified && (!lastVerified.receipt.passed || acceptedMutationRef)
            ? lastVerified.receiptRef
            : undefined
          node.pendingConflict = { ...args, receiptRef, acceptedMutationRef }
          const draftRef = saveDraft(exec.signal)
          outcome.value = { kind: 'spec-conflict' }
          exec.concludeTurn()
          return { escalated: 'spec_conflict', draftRef }
        },
      ),
    )
  }

  if (p.mode === 'leaf' && node.depth < deps.config.maxDepth && !node.discoveredFacts && !node.partitionFallback) {
    tools.push(
      tool(
        'request_split',
        'Return to planning only if independent boundaries emerged and there is room for verifier authors, child Workers and integration. Report verified facts and proposed boundaries. Only your report transfers to the new partition.',
        RequestSplitArgs,
        (args, exec) => {
          checkPartitionCapacity(deps.store, deps.config, node, 2, 'request_split')
          outcome.value = {
            kind: 'request-split',
            diagnostic: args.diagnostic,
            discoveredFacts: args.discoveredFacts,
          }
          exec.concludeTurn()
          return { escalated: 'request_split' }
        },
      ),
    )
  }

  if (p.reopenableUpstreams?.length) {
    const validUpstreams = new Set(p.reopenableUpstreams)
    tools.push(
      tool(
        'reopen_upstream',
        'Reopen a direct upstream sibling whose frozen delivery violates the published contract so the parent Planner can strengthen its verifier and re-run it.',
        ReopenUpstreamArgs,
        (args, exec) => {
          if (!validUpstreams.has(args.upstreamKey)) {
            throw new ToolArgsError([
              `Unknown or non-reopenable upstreamKey "${args.upstreamKey}". Valid upstreams: ${[...validUpstreams].join(', ')}`,
            ])
          }
          const draftRef = saveDraft(exec.signal)
          outcome.value = { kind: 'reopen-upstream', upstreamKey: args.upstreamKey, evidence: args.evidence }
          exec.concludeTurn()
          return { escalated: 'reopen_upstream', upstreamKey: args.upstreamKey, draftRef }
        },
      ),
    )
  }

  if (p.mode === 'integrate' && reopenableChildren.length) {
    const validKeys = new Set(reopenableChildren)
    tools.push(
      tool(
        'reopen_child',
        'Reopen a direct child whose delivery failed cross-boundary integration so the parent Planner can strengthen its verifier and re-run it.',
        ReopenChildArgs,
        (args, exec) => {
          if (!validKeys.has(args.childKey)) {
            throw new ToolArgsError([
              `Unknown childKey "${args.childKey}". Valid children: ${[...validKeys].join(', ')}`,
            ])
          }
          const draftRef = saveDraft(exec.signal)
          outcome.value = { kind: 'reopen-child', childKey: args.childKey, evidence: args.evidence }
          exec.concludeTurn()
          return { escalated: 'reopen_child', childKey: args.childKey, draftRef }
        },
      ),
    )
  }

  const available = new Set(tools.map((tool) => tool.name))
  const actions = [...available].filter((name) => name.startsWith('reopen_') ||
    name === 'request_split' || name === 'report_spec_conflict')
  const parent = node.parentId === null ? null : deps.store.getNode(node.parentId)
  const assignment = formatWorkerAssignment({
    partitionFiles,
    reopenableChildren,
    reopenableUpstreams: p.reopenableUpstreams ?? [],
    consumers: parent
      ? parent.children
          .map((id) => deps.store.getNode(id))
          .filter((sibling) => sibling.dependsOn.includes(node.key))
          .map((sibling) => sibling.key)
      : [],
    node,
    parentGoal: parent?.goal ?? null,
    mode: p.mode,
    inputFiles: inputManifest.files.map(({ path, bytes }) => ({ path, bytes })),
    interfaceFiles: interfaceManifest ? interfaceManifest.files.map((f) => f.path) : [],
    deliveries: mounts.map(({ path, revision, goal, files, handoffNote }) =>
      ({ path, revision, goal, files, handoffNote })),
    methodInstructions: deps.method.worker,
    methodFiles: methodFileNames,
    resumedDraft: !!node.workerDraftRef,
    maxRevisions: deps.config.maxRevisions,
  })

  try {
    const { sessionId } = await runTrackedSession(deps.store, deps.runner, {
      runId: node.runId,
      nodeId: node.id,
      role: p.mode === 'leaf' ? 'worker-leaf' : 'worker-integrate',
      parentSessionId: p.ctx.parentSessionId,
      model: deps.config.models.worker,
      config: deps.config,
      prompt: workerPrompt(p.mode, available),
      assignment,
      // A real rejection permits an in-session correction. If the runner stops,
      // that verdict still counts as a completed submission.
      isComplete: (phase) => outcome.value !== null &&
        (phase === 'stopped' || outcome.value.kind !== 'submitted' || !retryPrivateRejection),
      mounts,
      tools,
      runStarted: p.ctx.runStarted,
      signal: p.ctx.signal,
      beforeDispose: () => sandbox.drain(),
    })

    const resolved = outcome.value
    if (!resolved) {
      throw new Error(`Worker on "${node.key}" ended without calling submit or an escalation tool`)
    }
    return { ...resolved, sessionId }
  } finally {
    removeSandboxWorkspace(attemptDir)
  }
}

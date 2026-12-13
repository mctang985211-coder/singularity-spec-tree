import { randomUUID } from 'node:crypto'
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { ToolArgsError, type ToolDefinition } from '@deepseek-ai/dsh-tools'
import { z } from 'zod'
import { runTrackedSession, tool } from './llm.ts'
import { checkMutation, mutationSpec } from './mutation.ts'
import type { RuntimeDeps } from './planner.ts'
import { formatWorkerAssignment, workerIntegratePrompt, workerLeafPrompt } from './prompts.ts'
import {
  commandOutputPreview,
  removeSandboxWorkspace,
  Sandbox,
  sandboxCommandTool,
  sandboxFileTools,
} from './sandbox.ts'
import { relPath, type TaskNode, type VerifierReceipt } from './schema.ts'
import { toErr } from './store.ts'
import { materializeUpstreams, workerMounts } from './upstream.ts'
import { verifyDelivery } from './verifier.ts'

const SubmitArgs = z.strictObject({
  handoffNote: z.string().min(1),
})

const SpecConflictArgs = z.strictObject({
  evidence: z.string().min(1),
  suggestedFix: z.string().optional(),
})

const RequestSplitArgs = z.strictObject({
  diagnostic: z.string().min(1),
  discoveredFacts: z.string().min(1),
})

const ReopenChildArgs = z.strictObject({
  childKey: z.string().min(1),
  evidence: z.string().min(1),
})

const ReopenUpstreamArgs = z.strictObject({
  upstreamKey: z.string().min(1),
  evidence: z.string().min(1),
})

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
    ctx: { runStarted: number; signal: AbortSignal }
  },
): Promise<WorkerOutcome> {
  const { node } = p
  const publicVerifier = node.feedback === 'public' ? node.verifierRef : null
  let acceptedMutationRef: string | undefined
  let privateAttempts = 0
  const maxPrivateAttempts = deps.config.maxRevisions + 1
  node.state = 'executing'
  deps.store.saveNode(node)

  const attemptDir = join(
    deps.store.root,
    'work',
    `${node.id}-r${String(node.revision)}-${randomUUID().slice(0, 8)}`,
  )
  const workDir = join(attemptDir, 'work')
  const tmpDir = join(attemptDir, 'tmp')
  const inputDir = join(attemptDir, 'input')
  const interfaceDir = join(attemptDir, 'interface')
  const partitionInterfaceDir = join(attemptDir, 'partition-interface')
  const upstreamDir = join(attemptDir, 'upstream')
  const inheritedDir = join(attemptDir, 'inherited')
  const childrenDir = join(attemptDir, 'children')
  const methodDir = join(attemptDir, 'method')
  const verifierDir = join(attemptDir, 'verifier')
  for (const d of [workDir, tmpDir, inputDir, interfaceDir, childrenDir, methodDir, verifierDir]) {
    mkdirSync(d, { recursive: true })
  }
  if (node.workerDraftRef) deps.store.materialize(node.workerDraftRef, workDir)

  const inputManifest = deps.store.materialize(node.inputsRef, inputDir)
  const interfaceManifest = node.interfaceRef
    ? deps.store.materialize(node.interfaceRef, interfaceDir)
    : null
  const partitionFiles: string[] = []
  if (p.mode === 'integrate') {
    mkdirSync(partitionInterfaceDir)
    const partitionInterfaceRef = p.children?.[0]?.interfaceRef
    if (partitionInterfaceRef) {
      const manifest = deps.store.materialize(partitionInterfaceRef, partitionInterfaceDir)
      partitionFiles.push(...manifest.files.map((file) => file.path))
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
  if (methodFileNames.length) {
    const mRef = deps.store.putTextFiles('method', deps.method.workerFiles, 0o755)
    deps.store.materialize(mRef, methodDir)
  }
  if (publicVerifier) {
    deps.store.materialize(publicVerifier, verifierDir)
  }

  const sandbox = new Sandbox({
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
      throw new ToolArgsError([`Could not save the repair draft: ${toErr(cause).message}`])
    }
  }

  const tools: ToolDefinition[] = [
    ...sandboxFileTools(sandbox),
    sandboxCommandTool(sandbox, deps.config.commandMs),
    tool(
      'submit',
      'Freeze the declared Contract outputs under /work and run the authoritative Spec Verifier (reusing an identical passing run_verifier receipt in this session).',
      node.verifierOrigin === 'planner-spec'
        ? SubmitArgs.extend({ mutation: mutationSpec })
        : SubmitArgs,
      async (args, exec) => {
        const candidateRef = captureCandidate()

        if (node.feedback === 'private') {
          exec.signal.throwIfAborted()
          node.deliveryRef = candidateRef
          node.receiptRef = null
          node.handoffNote = args.handoffNote
          delete node.workerDraftRef
          deps.store.saveNode(node)
          const { receipt, receiptRef } = await verifyDelivery(deps, node, candidateRef, p, exec.signal)
          privateAttempts += 1
          const attemptsRemaining = Math.max(0, maxPrivateAttempts - privateAttempts)
          outcome.value = {
            kind: 'submitted',
            deliveryRef: candidateRef,
            receiptRef,
            handoffNote: args.handoffNote,
          }
          node.receiptRef = receiptRef
          deps.store.saveNode(node)
          if (!receipt.passed && !receipt.executionError && attemptsRemaining > 0) {
            return {
              submitted: false,
              passed: false,
              attemptsRemaining,
              feedback: 'The private root oracle rejected this candidate. Diagnose it against the public requirements and submit a corrected candidate, or report a locally reproduced child defect.',
            }
          }
          exec.concludeTurn()
          if (receipt.passed) {
            return { submitted: true, deliveryRef: candidateRef, passed: true }
          }
          if (receipt.executionError) {
            return {
              submitted: false,
              passed: false,
              attemptsRemaining: 0,
              feedback: 'The private root oracle could not complete verification.',
            }
          }
          return {
            submitted: true,
            deliveryRef: candidateRef,
            passed: false,
            attemptsRemaining: 0,
            feedback: 'The private root oracle rejected this candidate and no revision attempts remain.',
          }
        }

        const reused =
          lastVerified && lastVerified.candidateRef === candidateRef && lastVerified.receipt.passed
            ? lastVerified
            : null
        const { receipt, receiptRef } = reused ?? (await verifyDelivery(deps, node, candidateRef, p, exec.signal))
        acceptedMutationRef = undefined
        lastVerified = { candidateRef, receipt, receiptRef }

        if (!receipt.passed) {
          const execDetail = receipt.executionError ? ` (${receipt.executionError})` : ''
          throw new ToolArgsError([
            `Spec Verifier failed (exit=${String(receipt.exitCode)}, timedOut=${String(receipt.timedOut)})${execDetail}.\n` +
              `Fix the implementation and retry, or escalate via report_spec_conflict / reopen_upstream / request_split / reopen_child if appropriate.\n` +
              `STDOUT:\n${commandOutputPreview(receipt.stdout)}\nSTDERR:\n${commandOutputPreview(receipt.stderr)}`,
          ])
        }

        const mutation = 'mutation' in args
          ? await checkMutation(deps, node, p, workDir, candidateRef, receiptRef, mutationSpec.parse(args.mutation), exec.signal)
          : null
        if (mutation?.accepted) {
          acceptedMutationRef = mutation.mutantReceiptRef
          throw new ToolArgsError([
            'Verifier accepted the mutation. Report a genuine gap via report_spec_conflict. ' + JSON.stringify(mutation),
          ])
        }

        outcome.value = {
          kind: 'submitted',
          deliveryRef: candidateRef,
          receiptRef,
          handoffNote: args.handoffNote,
        }
        exec.concludeTurn()
        return { submitted: true, deliveryRef: candidateRef, passed: true, receiptRef, mutation }
      },
    ),
  ]

  if (publicVerifier) {
    tools.push(
      tool(
        'run_verifier',
        'Check declared outputs in a separate verifier sandbox. /candidate and /assembled only exist there. Follow the submission requirements after a passing check.',
        z.strictObject({}),
        async (_args, exec) => {
          const candidateRef = captureCandidate()
          const { receipt, receiptRef } = await verifyDelivery(deps, node, candidateRef, p, exec.signal)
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
        'Escalate concrete evidence that the planner-authored verifier itself is buggy, contradictory, or over-specified.',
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

  if (p.mode === 'leaf' && node.depth < deps.config.maxDepth) {
    tools.push(
      tool(
        'request_split',
        'Escalate that real sandbox complexity warrants partitioning this leaf into deeper independently verifiable sub-tasks.',
        RequestSplitArgs,
        (args, exec) => {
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

  if (p.mode === 'integrate' && p.children?.length) {
    const validKeys = new Set(p.children.map((c) => c.key))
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
          const target = p.children?.find((c) => c.key === args.childKey)
          if (target && target.revision >= deps.config.maxRevisions) {
            throw new ToolArgsError([
              `Child "${args.childKey}" has reached maxRevisions (${String(deps.config.maxRevisions)})`,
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

  const parent = node.parentId === null ? null : deps.store.getNode(node.parentId)
  const assignment = formatWorkerAssignment({
    partitionFiles,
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
    await runTrackedSession(deps.store, deps.runner, {
      runId: node.runId,
      nodeId: node.id,
      role: p.mode === 'leaf' ? 'worker-leaf' : 'worker-integrate',
      model: deps.config.models.worker,
      config: deps.config,
      prompt: p.mode === 'leaf' ? workerLeafPrompt : workerIntegratePrompt,
      assignment,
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
    return resolved
  } finally {
    removeSandboxWorkspace(attemptDir)
  }
}

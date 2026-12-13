import { isDeepStrictEqual } from 'node:util'
import { ToolArgsError } from '@deepseek-ai/dsh-tools'
import type { RuntimeDeps } from './planner.ts'
import { verifierReceipt, type TaskNode } from './schema.ts'
import { verifyDelivery } from './verifier.ts'

export async function replayRepair(deps: RuntimeDeps, child: TaskNode, signal: AbortSignal) {
  const { store } = deps
  const previous = store.getNode(child.id)
  const ref = previous.pendingConflict?.receiptRef ?? previous.receiptRef
  if (!ref && !previous.deliveryRef) return {}
  if (!ref || !child.parentId) throw new Error('Missing repair evidence')
  const original = store.readJson(ref, verifierReceipt)
  const conflict = previous.pendingConflict
  const validSource = conflict
    ? original.passed === Boolean(conflict.acceptedMutationRef)
    : original.passed && original.candidateRef === previous.deliveryRef && previous.state === 'passed'
  if (!validSource || original.verifierRef !== previous.verifierRef || original.origin !== previous.verifierOrigin) {
    throw new Error('Invalid repair evidence for ' + child.key)
  }
  const siblings = store.getNode(child.parentId).children.map((id) => store.getNode(id))
  const upstreamRefs: Record<string, string> = {}
  for (const key of child.dependsOn) {
    const upstream = siblings.find((node) => node.key === key)
    if (!upstream?.deliveryRef || upstream.state !== 'passed') throw new Error(`Missing upstream ${key}`)
    upstreamRefs[key] = upstream.deliveryRef
  }
  if (original.upstreamRefs && !isDeepStrictEqual(original.upstreamRefs, upstreamRefs)) {
    throw new Error('Repair dependencies changed')
  }
  const { receipt, receiptRef } = await verifyDelivery(deps, child, original.candidateRef, {
    upstreamRefs, inheritedRefs: original.inheritedRefs ?? {},
  }, signal)
  signal.throwIfAborted()
  if (receipt.executionError) {
    throw new ToolArgsError([
      `Replay execution error: ${receipt.executionError}. ${(receipt.stderr || receipt.stdout).slice(-400)}`,
    ])
  }
  if (conflict?.acceptedMutationRef) {
    if (!receipt.passed) throw new ToolArgsError(['Repair rejects the original passing delivery.'])
    const mutant = store.readJson(conflict.acceptedMutationRef, verifierReceipt)
    if (
      !mutant.passed ||
      mutant.verifierRef !== original.verifierRef ||
      mutant.candidateRef === original.candidateRef
    ) {
      throw new Error('Invalid mutation evidence')
    }
    const trial = await verifyDelivery(deps, child, mutant.candidateRef, {
      upstreamRefs, inheritedRefs: original.inheritedRefs ?? {},
    }, signal)
    signal.throwIfAborted()
    if (trial.receipt.executionError) {
      throw new ToolArgsError([`Mutation replay error: ${trial.receipt.executionError}`])
    }
    if (trial.receipt.passed) throw new ToolArgsError(['Repair still accepts the reported mutation.'])
    return { originalReceiptRef: ref, replayReceiptRef: receiptRef, mutationReplayRef: trial.receiptRef }
  }
  if (original.passed && receipt.passed) {
    throw new ToolArgsError([
      'Repaired verifier still accepts the reopened delivery. Check the reported behavior against the public contract.',
    ])
  }
  if (
    !original.passed &&
    !receipt.passed &&
    receipt.exitCode === original.exitCode &&
    receipt.stdout === original.stdout &&
    receipt.stderr === original.stderr
  ) {
    const detail = (receipt.stderr || receipt.stdout).trim().slice(-400)
    throw new ToolArgsError([
      `Repaired verifier produced the exact same rejection on the conflicted candidate; fix the reported verifier defect before committing.${detail ? ` Output: ${detail}` : ''}`,
    ])
  }
  return {
    originalReceiptRef: ref,
    replayReceiptRef: receiptRef,
    replayPassed: receipt.passed,
    ...(!receipt.passed
      ? { replayStdout: receipt.stdout.slice(-1000), replayStderr: receipt.stderr.slice(-1000) }
      : {}),
  }
}

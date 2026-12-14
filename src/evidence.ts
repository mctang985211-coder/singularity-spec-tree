import { artifactManifest, verifierReceipt, type TaskNode, type VerifierReceipt } from './schema.ts'
import type { Store } from './store.ts'

export function verificationPassed(exitCode: number | null, reward?: number) {
  return exitCode === 0 && (reward === undefined || reward > 0)
}

type Judgment = Pick<VerifierReceipt, 'passed' | 'exitCode' | 'timedOut' | 'executionError' | 'reward' | 'metrics'>

export function receiptStatus(receipt: Judgment) {
  if (receipt.executionError || receipt.timedOut) return 'execution-error'
  if (receipt.exitCode !== 0 && receipt.exitCode !== 10) return 'execution-error'
  if (receipt.metrics && receipt.reward === undefined) return 'execution-error'
  if (receipt.passed !== verificationPassed(receipt.exitCode, receipt.reward)) return 'execution-error'
  return receipt.passed ? 'passed' : 'rejected'
}

export function matchesReplay(original: Judgment, replay: Judgment) {
  const status = receiptStatus(original)
  return status !== 'execution-error' && receiptStatus(replay) === status &&
    original.exitCode === replay.exitCode && original.reward === replay.reward
}

export function isPrivateRejection(result: unknown): boolean {
  if (!result || typeof result !== 'object' || !('passed' in result) || result.passed !== false) return false
  if (!('submitted' in result)) return false
  if (result.submitted === true) return true
  return result.submitted === false && 'attemptsRemaining' in result &&
    typeof result.attemptsRemaining === 'number' && result.attemptsRemaining > 0
}

export function failureKind(
  error: string | null | undefined,
  requests: readonly { status?: number | null; error?: unknown }[],
) {
  const message = error ?? ''
  if (/(?:budget|output limit) exhausted|wall.time exceeded/i.test(message)) return 'budget'
  if (/verifier execution failed/i.test(message)) return 'verifier-error'
  // A retried HTTP failure does not explain a later role or tool failure.
  if (/ended without|role incomplete/i.test(message)) return 'execution-error'
  const last = requests.at(-1)
  if (last?.status === 402) return 'provider-quota'
  if (last && (!last.status || last.status >= 400 || last.error)) return 'transport'
  return 'execution-error'
}

export function hasPrivateOracle(node: TaskNode) {
  return node.feedback === 'private' && node.verifierOrigin === 'root-oracle'
}

export function rootEvidence(store: Store, runId: string) {
  const run = store.getRun(runId)
  if (!run.rootNodeId) throw Error('Missing root: ' + runId)
  const node = store.getNode(run.rootNodeId)
  if (
    node.runId !== runId ||
    node.parentId !== null ||
    node.depth !== 0 ||
    !hasPrivateOracle(node) ||
    !node.deliveryRef ||
    !node.receiptRef ||
    !run.ended
  ) {
    throw Error('Missing terminal private root: ' + runId)
  }
  const receipt = store.readJson(node.receiptRef, verifierReceipt)
  if (
    receipt.origin !== 'root-oracle' ||
    receiptStatus(receipt) === 'execution-error' ||
    receipt.candidateRef !== node.deliveryRef ||
    receipt.verifierRef !== node.verifierRef ||
    node.state !== (receipt.passed ? 'passed' : 'failed') ||
    run.verdict !== (receipt.passed ? 'pass' : 'fail')
  ) {
    throw Error('Invalid root evidence: ' + runId)
  }
  for (const ref of [node.inputsRef, node.verifierRef, node.deliveryRef]) {
    const manifest = store.readJson(ref, artifactManifest)
    for (const entry of manifest.files) store.readBlob(entry.blob)
  }
  return { run, node, receipt }
}

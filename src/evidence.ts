import { artifactManifest, verifierReceipt } from './schema.ts'
import type { Store } from './store.ts'

export function rootEvidence(store: Store, runId: string) {
  const run = store.getRun(runId)
  if (!run.rootNodeId) throw Error('Missing root: ' + runId)
  const node = store.getNode(run.rootNodeId)
  if (
    node.runId !== runId ||
    node.parentId !== null ||
    node.depth !== 0 ||
    node.feedback !== 'private' ||
    node.verifierOrigin !== 'root-oracle' ||
    !node.deliveryRef ||
    !node.receiptRef ||
    !run.ended
  ) {
    throw Error('Missing terminal private root: ' + runId)
  }
  const receipt = store.readJson(node.receiptRef, verifierReceipt)
  if (
    receipt.origin !== 'root-oracle' ||
    receipt.executionError ||
    receipt.timedOut ||
    receipt.candidateRef !== node.deliveryRef ||
    receipt.verifierRef !== node.verifierRef ||
    receipt.exitCode !== (receipt.passed ? 0 : 10) ||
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

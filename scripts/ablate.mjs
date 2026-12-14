import { mkdirSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { matchesReplay, receiptStatus } from '../src/evidence.ts'
import { artifactManifest, runConfig } from '../src/schema.ts'
import { configuredBackend } from '../src/sandbox-exec.ts'
import { Store } from '../src/store.ts'
import { verifyDelivery } from '../src/verifier.ts'
import { rootEvidence } from './evidence.mjs'

const [directory, runId, output] = process.argv.slice(2)
if (!directory || !runId || !output) {
  throw new Error('Usage: node scripts/ablate.mjs store run-id new-directory')
}
const source = Store.openReadOnly(resolve(directory))
mkdirSync(output, { mode: 0o700 })
const store = new Store(output)
try {
  const { run, node, receipt } = rootEvidence(source, runId)
  if (!receipt.passed || node.kind !== 'composite' || !node.deliveryRef || !node.verifierRef) {
    throw new Error('Expected passing composite root')
  }
  const config = source.readJson(run.configRef, runConfig)
  function copy(ref) {
    const manifest = source.readJson(ref, artifactManifest)
    for (const file of manifest.files) store.putBlob(source.readBlob(file.blob))
    store.putBlob(source.readBlob(ref))
    return manifest.files
  }
  const inputs = new Set(copy(node.inputsRef).map((file) => file.blob))
  copy(node.verifierRef)
  if (node.interfaceRef) copy(node.interfaceRef)
  const files = copy(node.deliveryRef)
  async function judge(candidateRef) {
    const { receipt: trialReceipt, receiptRef } = await verifyDelivery(
      { store, config, sandbox: configuredBackend() },
      node,
      candidateRef,
      { upstreamRefs: {}, inheritedRefs: {} },
      AbortSignal.timeout(config.verifyTimeoutMs),
    )
    return { receipt: trialReceipt, receiptRef }
  }
  function summarize({ receipt, receiptRef }) {
    const { candidateRef, passed, reward, exitCode, executionError } = receipt
    return { receiptRef, candidateRef, passed, reward, exitCode, executionError }
  }
  const replay = await judge(node.deliveryRef)
  if (!matchesReplay(receipt, replay.receipt)) throw new Error('Baseline replay failed')
  const baseline = summarize(replay)
  const results = []
  for (const child of source.listNodes(runId)) {
    if (!child.parentId || !child.deliveryRef) continue
    const originals = source.readJson(child.deliveryRef, artifactManifest).files
    const removed = files.filter(
      (file) =>
        file.bytes &&
        !inputs.has(file.blob) &&
        originals.some((entry) => entry.path === file.path && entry.blob === file.blob),
    )
    const row = { nodeId: child.id, key: child.key, removed: removed.map((file) => file.path) }
    if (!removed.length) {
      results.push({ ...row, status: 'unmapped' })
      continue
    }
    const retained = files.filter((file) => !removed.includes(file))
    const ref = store.putJson({ kind: 'artifact', outputs: retained.map((file) => file.path), files: retained })
    const trial = await judge(ref)
    results.push({ ...row, status: receiptStatus(trial.receipt), ...summarize(trial) })
  }
  writeFileSync(join(output, 'ablation.json'), JSON.stringify({ runId, baseline, results }, null, 2))
  console.log(results.map(({ key, status }) => ({ key, status })))
} finally {
  store.close()
  source.close()
}

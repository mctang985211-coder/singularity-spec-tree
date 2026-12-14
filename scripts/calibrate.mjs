import { resolve } from 'node:path'
import { receiptStatus } from '../src/evidence.ts'
import { artifactManifest } from '../src/schema.ts'
import { configuredBackend } from '../src/sandbox-exec.ts'
import { Store } from '../src/store.ts'
import { runVerifier } from '../src/verifier.ts'
import { freeze } from './paired.mjs'

const [protocol, directory, ...controls] = process.argv.slice(2)
if (!protocol || !directory || !controls.length) {
  throw new Error('Usage: node scripts/calibrate.mjs protocol store pass=dir fail=dir ...')
}
const store = new Store(resolve(directory))
try {
  const { tasks } = freeze(resolve(protocol), store, 'offline')
  if (tasks.length !== 1) throw new Error('Calibrate one task at a time')
  const [{ spec, verifierRef, inputsRef }] = tasks
  const { config } = spec
  const files = Object.fromEntries(
    store.readJson(verifierRef, artifactManifest).files.map(({ path, blob }) => [
      path,
      store.readBlob(blob).toString('utf8'),
    ]),
  )
  const observed = new Set()
  for (const control of controls) {
    const match = /^(pass|fail)=(.+)$/.exec(control)
    if (!match) throw new Error('Expected pass=dir or fail=dir')
    const [, expected, path] = match
    const candidateRef = store.captureDirectory(resolve(path), spec.outputs, config.maxArtifactBytes)
    const { receipt, receiptRef } = await runVerifier({
      store,
      sandbox: configuredBackend(),
      spec: { ...spec.verifier, files },
      verifierRef,
      inputsRef,
      candidateRef,
      origin: 'root-oracle',
      interfaceRef: null,
      env: config.env,
      extraReadonly: config.readonly,
      timeoutMs: config.verifyTimeoutMs,
    })
    console.log(JSON.stringify({ expected, candidateRef, receiptRef, exit: receipt.exitCode, passed: receipt.passed, reward: receipt.reward }))
    if (receiptStatus(receipt) !== (expected === 'pass' ? 'passed' : 'rejected')) {
      throw new Error(JSON.stringify(receipt))
    }
    observed.add(expected)
  }
  if (observed.size !== 2) throw new Error('Both positive and negative controls are required')
} finally {
  store.close()
}

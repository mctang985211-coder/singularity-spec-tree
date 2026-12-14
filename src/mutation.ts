import { ToolArgsError } from '@deepseek-ai/dsh-tools'
import { z } from 'zod'
import type { RuntimeDeps } from './planner.ts'
import { artifactManifest, pathsOverlap, type TaskNode } from './schema.ts'
import { verifyDelivery } from './verifier.ts'

export const mutationSpec = z.strictObject({
  path: z.string().min(1),
  replacement: z.string().regex(/^[^/\\]+$/).refine((name) => name !== '.' && name !== '..'),
  violation: z.string().trim().min(1),
})

export type MutationCheckResult =
  | {
      status: 'accepted' | 'rejected'
      accepted: boolean
      candidateRef: string
      receiptRef: string
      mutantRef: string
      mutantReceiptRef: string
      path: string
      replacement: string
      violation: string
    }
  | {
      status: 'error'
      accepted: false
      executionError: string
      candidateRef: string
      receiptRef: string
      mutantRef: string
      mutantReceiptRef: string
      path: string
      replacement: string
      violation: string
    }

export async function checkMutation(
  deps: RuntimeDeps,
  node: TaskNode,
  dependencies: Parameters<typeof verifyDelivery>[3],
  workDir: string,
  candidateRef: string,
  receiptRef: string,
  mutation: z.infer<typeof mutationSpec>,
  signal: AbortSignal,
): Promise<MutationCheckResult> {
  const { store, config } = deps
  const candidate = store.readJson(candidateRef, artifactManifest)
  const file = candidate.files.find((entry) => entry.path === mutation.path)
  if (!file || candidate.outputs.some((out) => pathsOverlap(out, mutation.replacement))) {
    throw new ToolArgsError(['Choose a delivered file and a separate replacement outside the outputs.'])
  }
  let replacementRef: string
  try {
    replacementRef = store.captureDirectory(workDir, [mutation.replacement], config.maxArtifactBytes)
  } catch (cause) {
    throw new ToolArgsError([String(cause)])
  }
  const replacement = store.readJson(replacementRef, artifactManifest).files.at(0)
  if (!replacement || replacement.path !== mutation.replacement || !replacement.bytes || replacement.blob === file.blob) {
    throw new ToolArgsError(['Replacement must be a distinct, nonempty regular file.'])
  }
  file.blob = replacement.blob
  file.bytes = replacement.bytes
  if (candidate.files.reduce((total, entry) => total + entry.bytes, 0) > config.maxArtifactBytes) {
    throw new ToolArgsError(['Mutated delivery exceeds maxArtifactBytes.'])
  }
  const mutantRef = store.putJson(candidate)
  const trial = await verifyDelivery(deps, node, mutantRef, dependencies, signal)
  signal.throwIfAborted()
  const { receipt } = trial
  const evidence = { candidateRef, receiptRef, mutantRef, mutantReceiptRef: trial.receiptRef, ...mutation }
  if (receipt.executionError) {
    return { ...evidence, status: 'error', accepted: false, executionError: receipt.executionError }
  }
  return { ...evidence, status: receipt.passed ? 'accepted' : 'rejected', accepted: receipt.passed }
}

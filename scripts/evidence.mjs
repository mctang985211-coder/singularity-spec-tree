import { createHash } from 'node:crypto'
import { lstatSync, readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { canonicalize } from 'json-canonicalize'

export { failureKind, rootEvidence } from '../src/evidence.ts'

/**
 * Compute deterministic content digest for any JSON-canonicalizable value.
 * @param {unknown} value
 * @returns {`sha256:${string}`}
 */
export function fingerprint(value) {
  return `sha256:${createHash('sha256').update(canonicalize(value)).digest('hex')}`
}

export function executionBackend() {
  const url = process.env.SINGULARITY_SANDBOX_EXEC_URL
  return url ? { kind: 'exec-bridge', endpointHash: fingerprint(url) } : { kind: 'bwrap' }
}

/** @param {string} path @returns {unknown} */
export function hashTree(path) {
  const stat = lstatSync(path)
  if (stat.isDirectory()) {
    const entries = readdirSync(path).sort().map((name) => [name, hashTree(join(path, name))])
    return [stat.mode, entries]
  }
  if (!stat.isFile()) throw new Error('Unsupported experiment file: ' + path)
  return [stat.mode, createHash('sha256').update(readFileSync(path)).digest('hex')]
}

/**
 * Sum usage counters across completed run records without requiring a global SQLite scan.
 * @param {readonly { requests: number; knownTokens: number; unknownRequests: number; committedTokens: number }[]} rows
 * @returns {{ requests: number; knownTokens: number; unknownRequests: number; committedTokens: number }}
 */
export function totalUsage(rows) {
  return rows.reduce(
    (sum, row) => ({
      requests: sum.requests + row.requests,
      knownTokens: sum.knownTokens + row.knownTokens,
      unknownRequests: sum.unknownRequests + row.unknownRequests,
      committedTokens: sum.committedTokens + row.committedTokens,
    }),
    { requests: 0, knownTokens: 0, unknownRequests: 0, committedTokens: 0 },
  )
}

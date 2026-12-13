import { createHash } from 'node:crypto'
import { canonicalize } from 'json-canonicalize'

export { rootEvidence } from '../src/evidence.ts'

/**
 * Compute deterministic content digest for any JSON-canonicalizable value.
 * @param {unknown} value
 * @returns {`sha256:${string}`}
 */
export function fingerprint(value) {
  return `sha256:${createHash('sha256').update(canonicalize(value)).digest('hex')}`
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

/**
 * Classify a run execution error separately from deliberate root-oracle rejection.
 * @param {string | null | undefined} error
 * @param {readonly { status?: number | null; error?: unknown }[]} requests
 * @returns {'budget' | 'verifier-error' | 'provider-quota' | 'transport' | 'execution-error'}
 */
export function failureKind(error, requests) {
  const message = error ?? ''
  if (/budget exhausted|wall.time exceeded/i.test(message)) return 'budget'
  if (/verifier execution failed/i.test(message)) return 'verifier-error'
  if (requests.some((r) => r.status === 402)) return 'provider-quota'
  if (requests.some((r) => !r.status || r.status >= 400 || Boolean(r.error))) return 'transport'
  return 'execution-error'
}

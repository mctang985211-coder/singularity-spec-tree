import { createHash } from 'node:crypto'
import { appendFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { z } from 'zod'
import { contribution } from '../src/contribution.ts'
import { hasPrivateOracle } from '../src/evidence.ts'
import { exportRunTrajectories, messageIdentity, submittedDelivery } from '../src/export.ts'
import { researchSources } from '../src/provenance.ts'
import { shaRef } from '../src/schema.ts'
import { Store } from '../src/store.ts'
import { readRunTraces } from '../src/trace.ts'
import { fingerprint, rootEvidence } from './evidence.mjs'

const [manifest, destination, flag, ...extra] = process.argv.slice(2)
if (!manifest || !destination || extra.length || (flag !== undefined && flag !== '--strip-reasoning')) {
  throw new Error('Usage: node scripts/corpus.mjs manifest.json output-directory [--strip-reasoning]')
}
const stripReasoning = flag === '--strip-reasoning'
const output = resolve(destination)
if (existsSync(output)) throw new Error('Output already exists')
const familyName = z.string().trim().min(1)
const { sources, heldOut, excludedVerifiers } = z
  .strictObject({
    heldOut: z.array(familyName),
    excludedVerifiers: z.array(shaRef).default([]),
    sources: z
      .array(
        z.strictObject({
          directory: z.string().min(1),
          family: familyName,
          runId: z.uuid(),
        }),
      )
      .min(1),
  })
  .parse(JSON.parse(readFileSync(manifest, 'utf8')))
const excluded = new Set(heldOut)
const excludedVerifierSet = new Set(excludedVerifiers)
const seen = new Set()
const runs = new Set()
const decisions = new Map()
const card = []
const inputs = new Map()

const byRun = new Map(sources.map((source) => [source.runId, source]))

function hasPlannerDecision(role, trace) {
  if (!trace) return false
  for (const res of trace.toolResults.values()) {
    if (
      role === 'planner-expand' &&
      res.plannerDecision?.accepted &&
      (res.plannerDecision.kind === 'commit_leaf' || res.plannerDecision.kind === 'commit_partition')
    ) {
      return true
    }
    if (role === 'planner-verifier' && res.plannerDecision?.accepted && res.plannerDecision.kind === 'commit_verifier') {
      return true
    }
    if (role === 'planner-repair' && res.repairOutcome?.accepted && res.repairOutcome.revision !== undefined) {
      return true
    }
  }
  return false
}

function collectDecision(run, task, record, trace) {
  if (!task || record.outcome !== 'completed' || !record.complete) return
  if (record.specAlignment === 'superseded') return
  if (run.verdict === 'pass' && !record.sftEligible) return
  if (record.role.startsWith('worker-')) {
    if (!submittedDelivery(record.messages, task)) return
  } else if (record.role.startsWith('planner-')) {
    if (!hasPlannerDecision(record.role, trace)) return
  } else {
    return
  }
  const { family, role, tools, messages, sessionId, rootReceiptRef, traceRef } = record
  const split = messages.findIndex((m) => m.role === 'assistant')
  if (split <= 0) return
  const prompt = messages.slice(0, split)
  const key = fingerprint([
    family,
    role,
    task.goal,
    task.outputs,
    task.inputsRef,
    task.interfaceRef,
    task.dependsOn,
    task.verifier,
    task.verifierRef,
    record.revision ?? task.revision,
    run.configRef,
    run.methodRef,
    record.provider,
    record.model,
    tools,
    prompt,
  ])
  const group = decisions.get(key) ?? { family, role, prompt, tools, pass: new Map(), fail: new Map() }
  const continuation = messages.slice(split)
  group[run.verdict].set(fingerprint(messageIdentity(continuation)), {
    runId: run.id,
    sessionId,
    nodeId: task.id,
    rootReceiptRef,
    traceRef,
    messages: continuation,
  })
  decisions.set(key, group)
}

function exportSource({ directory, runId, family }, emit) {
  if (runs.has(runId)) throw new Error('Repeated run')
  runs.add(runId)
  const root = resolve(dirname(manifest), directory)
  const store = Store.openReadOnly(root)
  try {
    const run = store.getRun(runId)
    if (!run.ended || !['pass', 'fail', 'completed', 'error'].includes(run.verdict)) {
      throw new Error('Expected terminal run: ' + runId)
    }
    const judged = run.verdict === 'pass' || run.verdict === 'fail'
    const node = run.rootNodeId ? store.getNode(run.rootNodeId) : null
    if (node && excludedVerifierSet.has(node.verifierRef)) {
      card.push({ family, runId, excluded: true, reason: 'excluded-verifier', added: 0 })
      return
    }
    if (judged && node && !hasPrivateOracle(node)) {
      card.push({ family, runId, excluded: true, reason: 'no-independent-root', added: 0 })
      return
    }
    if (judged) rootEvidence(store, runId)
    if (node) {
      const previous = inputs.get(node.inputsRef)
      if (previous && previous !== family) throw new Error('Input assigned to multiple families')
      inputs.set(node.inputsRef, family)
    }
    if (excluded.has(family)) {
      card.push({ family, runId, excluded: true, added: 0 })
      return
    }
    const sessions = store.listSessions(runId)
    const development = researchSources(store, runId)
    if (heldOut.length && sessions.some((s) => s.role === 'research')) {
      const isolated =
        development.length &&
        development.every((id) => {
          const source = byRun.get(id)
          return source && resolve(dirname(manifest), source.directory) === root && !excluded.has(source.family)
        })
      if (!isolated) {
        card.push({ family, runId, excluded: true, reason: 'unverified-research-sources', added: 0 })
        return
      }
    }
    const traces = readRunTraces(store, runId)
    const rows = new Map(exportRunTrajectories(store, runId, { traces }).map((row) => [row.sessionId, row]))
    const nodes = new Map(store.listNodes(runId).map((n) => [n.id, n]))
    const requests = store.db
      .prepare(
        `
      SELECT id, sessionId, purpose, provider, model, status, inputTokens, outputTokens,
             totalTokens, reservedTokens, requestRef, started, ended, error IS NOT NULL AS failed
      FROM requests WHERE runId=? ORDER BY started, rowid
    `,
      )
      .all(runId)
    for (const request of requests) emit('requests', { family, runId, ...request })
    const stats = {
      family,
      runId,
      development,
      verdict: run.verdict,
      added: 0,
      sessions: sessions.length,
      receipt: node?.receiptRef ?? null,
      inputs: node?.inputsRef ?? null,
      method: run.methodRef,
      config: run.configRef,
      delivery: node?.deliveryRef ?? null,
      usage: store.runUsage(runId),
      deliveries: contribution(store, [...nodes.values()], traces),
      roles: Object.create(null),
      selections: Object.create(null),
    }
    for (const s of sessions) {
      const task = nodes.get(s.nodeId)
      const trace = traces.get(s.id)
      const row = rows.get(s.id) ?? {
        runId,
        sessionId: s.id,
        nodeId: s.nodeId,
        role: s.role,
        provider: s.provider,
        model: s.model,
        revision: null,
        rootVerdict: run.verdict,
        sftEligible: false,
        tools: JSON.parse(s.toolsJson),
        messages: trace ? trace.messages : [],
      }
      const messages = stripReasoning
        ? row.messages.map((m) => {
            if (!('reasoning_content' in m)) return m
            const copy = { ...m }
            delete copy.reasoning_content
            return copy
          })
        : row.messages
      const validity = trace ? trace.validity : 'incomplete'
      const valid = validity === 'valid'
      const eligible = judged && valid && row.sftEligible
      let selection
      if (!s.traceRef) selection = 'missing-trace'
      else if (validity === 'malformed-tool-args') selection = 'malformed-tool-args'
      else if (!valid) selection = 'incomplete'
      else if (s.outcome !== 'completed') selection = 'unfinished'
      else if (!judged) selection = 'unjudged'
      else if (run.verdict !== 'pass') selection = 'root-rejected'
      else if (!eligible) selection = 'unattributed'
      else {
        const key = fingerprint([row.role, row.tools, messageIdentity(messages)])
        selection = seen.has(key) ? 'duplicate' : 'selected'
        seen.add(key)
      }
      const record = {
        family,
        ...row,
        messages,
        sftEligible: eligible,
        selection,
        complete: valid,
        outcome: s.outcome,
        started: s.started,
        ended: s.ended,
        traceRef: s.traceRef,
        rootReceiptRef: node?.receiptRef ?? null,
        parentId: task?.parentId ?? null,
        finalDeliveryRef: task?.deliveryRef ?? null,
        finalReceiptRef: task?.receiptRef ?? null,
      }
      emit('trajectories', record)
      stats.roles[s.role] = (stats.roles[s.role] ?? 0) + 1
      stats.selections[selection] = (stats.selections[selection] ?? 0) + 1
      if (selection === 'selected') {
        emit('sft', record)
        stats.added++
      }
      if (judged) collectDecision(run, task, record, trace)
    }
    card.push(stats)
  } finally {
    store.close()
  }
}

mkdirSync(dirname(output), { recursive: true })
const temp = mkdtempSync(output + '.tmp-')
try {
  const files = new Map()
  for (const name of ['trajectories', 'requests', 'sft', 'preferences']) {
    const path = join(temp, name + '.jsonl')
    writeFileSync(path, '')
    files.set(name, { path, hash: createHash('sha256'), count: 0 })
  }
  function emit(name, row) {
    const file = files.get(name)
    const line = JSON.stringify(row) + '\n'
    appendFileSync(file.path, line)
    file.hash.update(line)
    file.count++
  }
  for (const source of sources) exportSource(source, emit)
  for (const { family, role, prompt, tools, pass, fail } of decisions.values()) {
    // Identical continuations with conflicting labels are ambiguous.
    for (const key of pass.keys()) {
      if (fail.delete(key)) pass.delete(key)
    }
    const rejected = fail.values()
    for (const chosen of pass.values()) {
      const next = rejected.next()
      if (next.done) break
      emit('preferences', { family, role, prompt, tools, chosen, rejected: next.value })
    }
  }
  const digests = {}
  const counts = {}
  for (const [name, file] of files) {
    digests[name] = 'sha256:' + file.hash.digest('hex')
    counts[name] = file.count
  }
  const extraCard = excludedVerifiers.length ? { excludedVerifiers } : {}
  writeFileSync(
    join(temp, 'card.json'),
    JSON.stringify(
      {
        heldOut,
        ...extraCard,
        card,
        digests,
        counts,
        stripReasoning,
        manifestRef: fingerprint({ sources, heldOut, ...extraCard }),
        examples: counts.sft,
        pairs: counts.preferences,
      },
      null,
      2,
    ),
  )
  renameSync(temp, output)
} finally {
  rmSync(temp, { recursive: true, force: true })
}

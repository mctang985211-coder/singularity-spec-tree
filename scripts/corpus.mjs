import { createHash } from 'node:crypto'
import { appendFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { z } from 'zod'
import { contribution } from '../src/contribution.ts'
import {
  exportRunTrajectories,
  messageIdentity,
  parseDshTrace,
  submittedDelivery,
  traceValidity,
} from '../src/export.ts'
import { researchSources } from '../src/provenance.ts'
import { Store } from '../src/store.ts'
import { fingerprint, rootEvidence } from './evidence.mjs'

const [manifest, destination, flag, ...extra] = process.argv.slice(2)
if (!manifest || !destination || extra.length || (flag !== undefined && flag !== '--strip-reasoning')) {
  throw new Error('Usage: node scripts/corpus.mjs manifest.json output-directory [--strip-reasoning]')
}
const stripReasoning = flag === '--strip-reasoning'
const output = resolve(destination)
if (existsSync(output)) throw new Error('Output already exists')
const familyName = z.string().trim().min(1)
const { sources, heldOut } = z
  .strictObject({
    heldOut: z.array(familyName),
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
const seen = new Set()
const runs = new Set()
const decisions = new Map()
const card = []
const inputs = new Map()

const byRun = new Map(sources.map((source) => [source.runId, source]))

function hasPlannerDecision(role, messages) {
  const calls = new Map()
  for (const message of messages) {
    if (message.role === 'assistant') {
      for (const call of message.tool_calls ?? []) calls.set(call.id, call.function.name)
      continue
    }
    if (message.role !== 'tool') continue
    const toolName = calls.get(message.tool_call_id)
    let result
    try {
      result = JSON.parse(message.content)
    } catch {
      continue
    }
    if (!result || typeof result !== 'object') continue
    if (role === 'planner-expand') {
      if (
        (toolName === 'commit_leaf' && result.committed === 'leaf') ||
        (toolName === 'commit_partition' && result.proposed === 'partition')
      ) {
        return true
      }
    } else if (role === 'planner-verifier' && toolName === 'commit_verifier' && 'committed' in result) {
      return true
    } else if (role === 'planner-repair' && toolName === 'commit_repair' && 'repaired' in result && 'revision' in result) {
      return true
    }
  }
  return false
}

function collectDecision(run, task, record) {
  if (!task || record.outcome !== 'completed' || !record.complete) return
  if (record.specAlignment === 'superseded') return
  if (run.verdict === 'pass' && !record.sftEligible) return
  if (record.role.startsWith('worker-')) {
    if (!submittedDelivery(record.messages, task)) return
  } else if (record.role.startsWith('planner-')) {
    if (!hasPlannerDecision(record.role, record.messages)) return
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
  const db = new DatabaseSync(join(root, 'spec-tree.sqlite'), { readOnly: true })
  const store = Object.assign(Object.create(Store.prototype), { root, db })
  try {
    db.exec('BEGIN')
    const run = store.getRun(runId)
    if (!run.ended || !['pass', 'fail', 'completed', 'error'].includes(run.verdict)) {
      throw new Error('Expected terminal run: ' + runId)
    }
    const judged = run.verdict === 'pass' || run.verdict === 'fail'
    const node = judged
      ? rootEvidence(store, runId).node
      : run.rootNodeId
        ? store.getNode(run.rootNodeId)
        : null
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
    const rows = new Map(exportRunTrajectories(store, runId).map((row) => [row.sessionId, row]))
    const nodes = new Map(store.listNodes(runId).map((n) => [n.id, n]))
    const requests = db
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
      deliveries: contribution(store, [...nodes.values()]),
      roles: Object.create(null),
      selections: Object.create(null),
    }
    for (const s of sessions) {
      const task = nodes.get(s.nodeId)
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
        messages: s.traceRef ? parseDshTrace(store.readBlob(s.traceRef).toString('utf8')) : [],
      }
      if (stripReasoning) {
        for (const m of row.messages) delete m.reasoning_content
      }
      const validity = traceValidity(row.messages)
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
        const key = fingerprint([row.role, row.tools, messageIdentity(row.messages)])
        selection = seen.has(key) ? 'duplicate' : 'selected'
        seen.add(key)
      }
      const record = {
        family,
        ...row,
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
      if (judged) collectDecision(run, task, record)
    }
    card.push(stats)
  } finally {
    db.close()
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
  writeFileSync(
    join(temp, 'card.json'),
    JSON.stringify(
      {
        heldOut,
        card,
        digests,
        counts,
        stripReasoning,
        manifestRef: fingerprint({ sources, heldOut }),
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

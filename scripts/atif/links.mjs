/** @import { AtifStep } from './schema.mjs' */

// Only historical sessions without session_targets need to recover targets from their assignment.
/** @param {string} assignment */
export function parseRepairTarget(assignment) {
  const m = /^# Local Spec Repair for Child "([^"]+)" \(Revision (\d+)\)/m.exec(assignment)
  return m ? { childKey: m[1], revision: Number(m[2]) } : null
}

/** @param {string} assignment */
export function parseVerifierChildKey(assignment) {
  const idx = assignment.indexOf('Child contract\n')
  if (idx < 0) return null
  const slice = assignment.slice(idx + 15).split(/\n\n(?:Partition rationale \(context only\)|Upstream contracts)\n/, 1)[0]
  try {
    const parsed = JSON.parse(slice)
    return parsed && typeof parsed.key === 'string' ? parsed.key : null
  } catch {
    return null
  }
}

/** @param {AtifStep} step @param {string} targetSessionId @param {string} runId @param {string | undefined} [toolCallId] */
function attachSubagentRef(step, targetSessionId, runId, toolCallId) {
  const results = (step.observation ??= { results: [] }).results
  const ref = { trajectory_id: targetSessionId, session_id: runId }
  const target = results.find((r) => toolCallId && r.source_call_id === toolCallId) ?? results.at(-1)
  if (target) {
    const refs = (target.subagent_trajectory_ref ??= [])
    if (!refs.some((r) => r.trajectory_id === targetSessionId)) refs.push(ref)
    return
  }
  const callId = toolCallId ?? step.tool_calls?.[0]?.tool_call_id
  results.push({ ...(callId ? { source_call_id: callId } : {}), subagent_trajectory_ref: [ref] })
}

const PREFERRED_KINDS = /** @type {Record<string, readonly string[]>} */ ({
  'planner-repair': ['report_spec_conflict', 'reopen_child', 'reopen_upstream'],
  'planner-expand': ['request_split', 'commit_partition', 'commit_repair'],
  'planner-verifier': ['commit_partition'],
  'worker-leaf': ['commit_leaf', 'commit_repair', 'commit_partition'],
  'worker-integrate': ['commit_partition', 'commit_repair'],
})

/** @param {any} parent @param {any} sub @returns {{ step: AtifStep; toolCallId: string | undefined }} */
function pickParentStep(parent, sub) {
  const events = parent.parsed.toolEvents
  for (const kind of PREFERRED_KINDS[sub.session.role] ?? []) {
    const exact = sub.repairTarget ? events.findLast((e) => e.kind === kind && e.childKey === sub.repairTarget.childKey) : undefined
    const matched = exact ?? events.findLast((e) => e.kind === kind)
    if (matched) return { step: matched.step, toolCallId: matched.toolCallId }
  }
  const lastEvent = events.at(-1)
  if (lastEvent) return { step: lastEvent.step, toolCallId: lastEvent.toolCallId }
  return {
    step: parent.parsed.steps.findLast((s) => s.source === 'agent') ?? parent.parsed.steps.at(-1),
    toolCallId: undefined,
  }
}

export function linkSessions(builtSessions, rootEntry, nodes, runId) {
  const byId = new Map(builtSessions.map((b) => [b.session.id, b]))
  const subagentEntries = builtSessions.filter((b) => b.session.id !== rootEntry.session.id)
  const linked = new Set([rootEntry.session.id])
  const linkedRepairs = new Set()

  const linkTarget = (parent, step, target, toolCallId) => {
    if (target.session.id === parent.session.id) return
    attachSubagentRef(step, target.session.id, runId, toolCallId)
    linked.add(target.session.id)
  }

  // Primary causal link: persisted session_start.parentSessionId.
  for (const sub of subagentEntries) {
    const parent = sub.start?.parentSessionId ? byId.get(sub.start.parentSessionId) : undefined
    if (!parent) continue
    const picked = pickParentStep(parent, sub)
    linkTarget(parent, picked.step, sub, picked.toolCallId)
    if (sub.session.role === 'planner-repair') linkedRepairs.add(sub.session.id)
  }

  // Legacy fallback for historical stores written before session_start.parentSessionId.
  if (linked.size < builtSessions.length) {
    const unlinked = () => subagentEntries.filter((b) => !linked.has(b.session.id))
    const nextExpand = (nodeId, started) =>
      builtSessions.find((b) => b.node.id === nodeId && b.session.role === 'planner-expand' && b.session.started > started)?.session.started ?? Infinity

    for (const entry of builtSessions) {
      const { session, node, parsed } = entry
      for (const ev of parsed.toolEvents) {
        if (ev.kind === 'commit_leaf') {
          const upper = nextExpand(node.id, session.started)
          const inWin = unlinked().filter((b) => b.node.id === node.id && b.session.role === 'worker-leaf' && b.session.started >= session.started && b.session.started < upper)
          const sameRev = inWin.filter((b) => (b.start?.revision ?? 0) === (entry.start?.revision ?? 0))
          for (const t of sameRev.length ? sameRev : inWin) linkTarget(entry, ev.step, t, ev.toolCallId)
        } else if (ev.kind === 'commit_partition') {
          const upper = nextExpand(node.id, session.started)
          const roles = new Set(['planner-verifier', 'worker-integrate', ...(node.partitionFallback ? ['worker-leaf'] : [])])
          for (const b of unlinked()) {
            if (b.node.id === node.id && roles.has(b.session.role) && b.session.started >= session.started && b.session.started < upper) linkTarget(entry, ev.step, b, ev.toolCallId)
          }
          for (const childId of node.children) {
            const child = unlinked().find((b) => b.node.id === childId && b.session.role === 'planner-expand')
              ?? unlinked().find((b) => b.node.id === childId && b.session.role === 'worker-leaf')
            if (child) linkTarget(entry, ev.step, child, ev.toolCallId)
          }
        } else if (ev.kind === 'report_spec_conflict' || ev.kind === 'reopen_child' || ev.kind === 'reopen_upstream') {
          const plannerNodeId = ev.kind === 'reopen_child' ? node.id : node.parentId
          const targetKey = ev.childKey ?? node.key
          const cands = unlinked().filter((b) => !linkedRepairs.has(b.session.id) && b.session.role === 'planner-repair' && b.node.id === plannerNodeId && b.repairTarget?.childKey === targetKey)
          const repair = cands.find((b) => b.session.started >= session.started) ?? cands[0]
          if (repair) { linkedRepairs.add(repair.session.id); linkTarget(entry, ev.step, repair, ev.toolCallId) }
        } else if (ev.kind === 'request_split') {
          const next = unlinked().find((b) => b.node.id === node.id && b.session.role === 'planner-expand' && b.session.started > session.started)
          if (next) linkTarget(entry, ev.step, next, ev.toolCallId)
        } else if (ev.kind === 'commit_repair') {
          const child = nodes.find((n) => n.parentId === node.id && n.key === ev.childKey)
          if (!child) continue
          for (const nr of unlinked()) {
            if (nr.node.id === child.id && (nr.session.role === 'worker-leaf' || nr.session.role === 'worker-integrate') &&
                (ev.targetRevision !== undefined && nr.start?.revision === ev.targetRevision ? true : nr.session.started >= session.started)) {
              linkTarget(entry, ev.step, nr, ev.toolCallId)
            }
          }
        }
      }
    }
  }

  const unlinkedSubagents = []
  for (const sub of subagentEntries) {
    if (linked.has(sub.session.id)) continue
    const fb =
      builtSessions.find((b) => b.session.id !== sub.session.id && b.node.id === sub.node.id && b.parsed.toolEvents.some((e) => e.kind === 'commit_leaf')) ??
      builtSessions.find((b) => b.session.id !== sub.session.id && b.node.id === sub.node.parentId && b.parsed.toolEvents.some((e) => e.kind === 'commit_partition'))
    const fbEv = fb?.parsed.toolEvents.find((e) => e.kind === 'commit_leaf' || e.kind === 'commit_partition')
    if (fb && fbEv) linkTarget(fb, fbEv.step, sub, fbEv.toolCallId)
    else unlinkedSubagents.push({ trajectory_id: sub.session.id, session_id: runId, nodeId: sub.node.id, role: sub.session.role })
  }
  return { subagentEntries, unlinkedSubagents }
}

import type { TaskNode } from './schema.ts'
import type { Store } from './store.ts'
import type { workerMounts } from './upstream.ts'

type Mount = Pick<ReturnType<typeof workerMounts>[number], 'path' | 'id' | 'deliveryRef' | 'receiptRef' | 'revision'>
export type SessionTarget = { childKey: string; revision: number }
export type SessionStart = Pick<TaskNode, 'revision' | 'state' | 'kind' | 'verifierRef'> & {
  mounts?: Mount[]
  target?: SessionTarget
  parentSessionId?: string | null
}

export function sessionStarts(store: Store, runId: string) {
  const starts = new Map<string, SessionStart>()
  if (!store.db.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_start'").get()) return starts
  const rows = store.db.prepare(`
    SELECT t.* FROM session_start t JOIN sessions s ON t.sessionId=s.id WHERE s.runId=?
  `).all(runId) as {
    sessionId: string
    revision: number
    state: TaskNode['state']
    kind: TaskNode['kind']
    verifierRef: string
    parentSessionId?: string | null
  }[]
  for (const { sessionId, parentSessionId, ...snapshot } of rows) {
    starts.set(sessionId, parentSessionId ? { ...snapshot, parentSessionId } : snapshot)
  }
  if (store.db.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_mounts'").get()) {
    const mounts = store.db.prepare('SELECT sessionId, mounts FROM session_mounts JOIN sessions ON sessions.id=sessionId WHERE runId=?')
    for (const row of mounts.all(runId)) {
      const start = starts.get(String(row.sessionId))
      if (start) start.mounts = JSON.parse(String(row.mounts)) as Mount[]
    }
  }
  if (store.db.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_targets'").get()) {
    const targets = store.db.prepare('SELECT sessionId, childKey, revision FROM session_targets JOIN sessions ON sessions.id=sessionId WHERE runId=?')
    for (const row of targets.all(runId)) {
      const start = starts.get(String(row.sessionId))
      if (start) start.target = { childKey: String(row.childKey), revision: Number(row.revision) }
    }
  }
  return starts
}

export function startSession(
  store: Store,
  session: Parameters<Store['saveSession']>[0],
  mounts?: Mount[],
  target?: SessionTarget,
  parentSessionId?: string,
) {
  store.transact(() => {
    store.saveSession(session)
    if (target) {
      store.db.prepare('INSERT INTO session_targets VALUES (?, ?, ?)').run(session.id, target.childKey, target.revision)
    }
    if (mounts) {
      const evidence = mounts.map(({ path, id, revision, deliveryRef, receiptRef }) =>
        ({ path, id, revision, deliveryRef, receiptRef }))
      store.db.prepare('INSERT INTO session_mounts VALUES (?, ?)').run(session.id, JSON.stringify(evidence))
    }
    store.db.prepare(`
      INSERT INTO session_start(sessionId, revision, state, kind, verifierRef, parentSessionId)
      SELECT ?, revision, state, kind, json_extract(data, '$.verifierRef'), ?
      FROM nodes WHERE id=? AND runId=?
    `).run(session.id, parentSessionId ?? null, session.nodeId, session.runId)
  })
}

export function researchSources(store: Store, runId: string) {
  if (!store.db.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='research_sources'").get()) return []
  return store.db.prepare('SELECT developmentId FROM research_sources WHERE researchId=? ORDER BY developmentId')
    .all(runId).map((row) => String(row.developmentId))
}

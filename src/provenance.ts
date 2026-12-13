import type { TaskNode } from './schema.ts'
import type { Store } from './store.ts'
import type { workerMounts } from './upstream.ts'

type Mount = Pick<ReturnType<typeof workerMounts>[number], 'path' | 'id' | 'deliveryRef' | 'receiptRef' | 'revision'>
export type SessionStart = Pick<TaskNode, 'revision' | 'state' | 'kind' | 'verifierRef'> & { mounts?: Mount[] }

export function sessionStarts(store: Store, runId: string) {
  const starts = new Map<string, SessionStart>()
  if (!store.db.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_start'").get()) return starts
  const rows = store.db.prepare(`
    SELECT t.* FROM session_start t JOIN sessions s ON t.sessionId=s.id WHERE s.runId=?
  `).all(runId) as { sessionId: string; revision: number; state: TaskNode['state']; kind: TaskNode['kind']; verifierRef: string }[]
  for (const { sessionId, ...snapshot } of rows) starts.set(sessionId, snapshot)
  if (store.db.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_mounts'").get()) {
    const mounts = store.db.prepare('SELECT sessionId, mounts FROM session_mounts JOIN sessions ON sessions.id=sessionId WHERE runId=?')
    for (const row of mounts.all(runId)) {
      const start = starts.get(String(row.sessionId))
      if (start) start.mounts = JSON.parse(String(row.mounts)) as Mount[]
    }
  }
  return starts
}

export function startSession(store: Store, session: Parameters<Store['saveSession']>[0], mounts?: Mount[]) {
  store.transact(() => {
    store.saveSession(session)
    if (mounts) {
      const evidence = mounts.map(({ path, id, revision, deliveryRef, receiptRef }) =>
        ({ path, id, revision, deliveryRef, receiptRef }))
      store.db.prepare('INSERT INTO session_mounts VALUES (?, ?)').run(session.id, JSON.stringify(evidence))
    }
    store.db.prepare(`
      INSERT INTO session_start SELECT ?, revision, state, kind, json_extract(data, '$.verifierRef')
      FROM nodes WHERE id=? AND runId=?
    `).run(session.id, session.nodeId, session.runId)
  })
}

export function researchSources(store: Store, runId: string) {
  if (!store.db.prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name='research_sources'").get()) return []
  return store.db.prepare('SELECT developmentId FROM research_sources WHERE researchId=? ORDER BY developmentId')
    .all(runId).map((row) => String(row.developmentId))
}

import { LlmError } from '@deepseek-ai/dsh-llm'
import type { RunConfig } from './schema.ts'
import type { Store } from './store.ts'

type BudgetScope = { runId: string; config: Pick<RunConfig, 'budget'>; runStarted: number }

export function readRunBudget(store: Store, scope: BudgetScope) {
  const limits = scope.config.budget
  const usage = { ...store.runUsage(scope.runId), wallMs: Date.now() - scope.runStarted }
  return {
    limits,
    usage,
    remaining: {
      requests: limits.requests - usage.requests,
      tokens: limits.tokens - usage.committedTokens,
      wallMs: limits.wallMs - usage.wallMs,
    },
  }
}

export function admitBudget(store: Store, scope: BudgetScope, reservedTokens: number): void {
  const { remaining } = readRunBudget(store, scope)
  if (remaining.requests < 1 || remaining.tokens < reservedTokens || remaining.wallMs <= 0) {
    throw new LlmError('Run budget exhausted', 'BUDGET')
  }
}

export function claimRun(store: Store, runId: string): void {
  const owner = store.db.prepare('SELECT pid FROM run_owners WHERE runId=?').get(runId)
  if (owner?.pid != null) {
    const pid = Number(owner.pid)
    let running = true
    try {
      process.kill(pid, 0)
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ESRCH') throw error
      running = false
    }
    if (running) throw new Error(`Run ${runId} is active in process ${String(pid)}`)
  }
  store.db.prepare(`
    INSERT INTO run_owners(runId, pid) VALUES(?, ?)
    ON CONFLICT(runId) DO UPDATE SET pid=excluded.pid
  `).run(runId, process.pid)
}

export function releaseRun(store: Store, runId: string): void {
  store.db.prepare('UPDATE run_owners SET pid=NULL WHERE runId=? AND pid=?').run(runId, process.pid)
}

export function reconcileInterruptedRun(store: Store, runId: string): string {
  return store.transact(() => {
    const run = store.getRun(runId)
    if (!run.rootNodeId) throw new Error(`Run ${runId} has no root node to resume`)
    if (run.verdict === 'pass' || run.verdict === 'fail') {
      throw new Error(`Run ${runId} has a terminal root verdict`)
    }
    if (!store.db.prepare('SELECT 1 FROM run_owners WHERE runId=?').get(runId)) {
      throw new Error(`Run ${runId} has no recoverable process ownership record`)
    }
    claimRun(store, runId)
    const now = Date.now()
    store.db.prepare(
      `UPDATE sessions SET outcome='failed', error=coalesce(error,'Run interrupted before session completed'),
         ended=coalesce(ended,?) WHERE runId=? AND outcome='running'`,
    ).run(now, runId)
    store.db.prepare(
      `UPDATE requests SET error=coalesce(error,'Run interrupted before HTTP response completed'),
         ended=? WHERE runId=? AND ended IS NULL`,
    ).run(now, runId)

    for (const node of store.listNodes(runId)) {
      if (node.state !== 'expanding' && node.state !== 'executing' && node.state !== 'failed') continue
      node.state = node.kind ? 'expanded' : 'pending'
      if (node.id !== run.rootNodeId || !node.deliveryRef) {
        node.deliveryRef = null
        node.receiptRef = null
      }
      node.error = null
      store.saveNode(node)
    }
    store.db.prepare("UPDATE runs SET verdict='running', ended=NULL, error=NULL WHERE id=?").run(runId)
    return run.rootNodeId
  })
}

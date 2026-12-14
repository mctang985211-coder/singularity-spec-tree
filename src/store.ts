import { createHash, randomUUID } from 'node:crypto'
import { chmodSync, existsSync, lstatSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { DatabaseSync } from 'node:sqlite'
import { pathToFileURL } from 'node:url'
import { canonicalize } from 'json-canonicalize'
import { storeSchema } from './database.ts'
import { artifactManifest, relPath, type ArtifactManifest, type SessionRole, type TaskNode } from './schema.ts'

export function toErr(cause: unknown): Error {
  return cause instanceof Error ? cause : new Error(String(cause))
}

export class Store {
  readonly root: string
  readonly db: DatabaseSync
  readonly readOnly: boolean

  static openReadOnly(root: string): Store {
    return new Store(root, { readOnly: true })
  }

  constructor(root: string, options?: { readOnly?: boolean }) {
    this.root = root
    this.readOnly = options?.readOnly === true
    const dbPath = join(root, 'spec-tree.sqlite')
    if (this.readOnly) {
      if (!existsSync(dbPath)) throw new Error(`Store database not found: ${dbPath}`)
      const hasWalFiles = existsSync(dbPath + '-wal') || existsSync(dbPath + '-shm')
      const target = hasWalFiles ? dbPath : `${pathToFileURL(dbPath).href}?immutable=1`
      this.db = new DatabaseSync(target, { readOnly: true })
      return
    }
    mkdirSync(join(root, 'objects', 'sha256'), { recursive: true })
    mkdirSync(join(root, 'work'), { recursive: true })
    this.db = new DatabaseSync(dbPath)
    this.db.exec('PRAGMA busy_timeout = 5000; PRAGMA journal_mode = WAL; PRAGMA foreign_keys = ON;')
    this.db.exec(storeSchema)
    this.transact(() => {
      if (!this.db.prepare("SELECT 1 FROM pragma_table_info('sessions') WHERE name='failureCode'").get()) {
        // Only pre-code stores used this exact serialization for an author hitting max-tokens.
        this.db.exec(`
          ALTER TABLE sessions ADD COLUMN failureCode TEXT;
          UPDATE sessions SET failureCode='output-limit'
          WHERE outcome='failed' AND error='AggregateError: LlmError: Role output limit exhausted';
        `)
      }
      if (!this.db.prepare("SELECT 1 FROM pragma_table_info('session_start') WHERE name='parentSessionId'").get()) {
        this.db.exec('ALTER TABLE session_start ADD COLUMN parentSessionId TEXT;')
      }
    })
  }

  private assertWritable(): void {
    if (this.readOnly) throw new Error('Store is open read-only')
  }

  close() {
    this.db.close()
  }

  transact<T>(fn: () => T): T {
    this.assertWritable()
    this.db.exec('BEGIN IMMEDIATE')
    try {
      const value = fn()
      this.db.exec('COMMIT')
      return value
    } catch (cause) {
      this.db.exec('ROLLBACK')
      throw cause
    }
  }

  private blobPath(ref: string): string {
    const [, hex] = ref.split(':')
    if (!hex || !/^[0-9a-f]{64}$/.test(hex)) throw new Error(`Invalid content ref: ${ref}`)
    return join(this.root, 'objects', 'sha256', hex)
  }

  putBlob(content: string | Uint8Array): string {
    this.assertWritable()
    const buf = typeof content === 'string' ? Buffer.from(content, 'utf8') : Buffer.from(content)
    const hex = createHash('sha256').update(buf).digest('hex')
    const path = join(this.root, 'objects', 'sha256', hex)
    if (!existsSync(path)) {
      const temporary = path + '.' + randomUUID()
      try {
        writeFileSync(temporary, buf)
        renameSync(temporary, path)
      } finally {
        rmSync(temporary, { force: true })
      }
    }
    return `sha256:${hex}`
  }

  readBlob(ref: string): Buffer {
    const bytes = readFileSync(this.blobPath(ref))
    if ('sha256:' + createHash('sha256').update(bytes).digest('hex') !== ref) {
      throw new Error(`Corrupt content reference: ${ref}`)
    }
    return bytes
  }

  putJson(value: unknown): string {
    return this.putBlob(canonicalize(value))
  }

  getJson(ref: string): unknown {
    return JSON.parse(this.readBlob(ref).toString('utf8')) as unknown
  }

  readJson<T>(ref: string, schema: { parse: (v: unknown) => T }): T {
    return schema.parse(this.getJson(ref))
  }

  putTextFiles(
    kind: ArtifactManifest['kind'],
    files: Record<string, string>,
    mode = 0o644,
    maxBytes?: number,
  ): string {
    const seen = new Set<string>()
    const prepared: { path: string; buf: Buffer }[] = []
    let totalBytes = 0
    for (const [raw, content] of Object.entries(files)) {
      const path = relPath(raw)
      if (seen.has(path)) throw new Error(`Duplicate file path: ${path}`)
      seen.add(path)
      const buf = Buffer.from(content, 'utf8')
      totalBytes += buf.length
      if (maxBytes !== undefined && totalBytes > maxBytes) {
        throw new Error(`Artifact exceeds maxArtifactBytes (${String(maxBytes)}): ${path}`)
      }
      prepared.push({ path, buf })
    }
    for (const { path } of prepared) {
      for (let parent = dirname(path); parent !== '.'; parent = dirname(parent)) {
        if (seen.has(parent)) throw new Error(`Overlapping file paths: "${parent}" and "${path}"`)
      }
    }
    const entries = prepared
      .sort((a, b) => a.path.localeCompare(b.path))
      .map(({ path, buf }) => ({ path, blob: this.putBlob(buf), mode, bytes: buf.length }))
    return this.putJson({
      kind,
      outputs: entries.map((e) => e.path),
      files: entries,
    } satisfies ArtifactManifest)
  }

  captureDirectory(
    dir: string,
    outputs: readonly string[],
    maxBytes: number,
    kind: ArtifactManifest['kind'] = 'artifact',
  ): string {
    const files: ArtifactManifest['files'] = []
    let totalBytes = 0

    const walk = (abs: string, rel: string) => {
      const st = lstatSync(abs)
      if (st.isSymbolicLink()) throw new Error(`Symlink output is not permitted: ${rel}`)
      if (st.isDirectory()) {
        for (const name of readdirSync(abs).sort()) {
          walk(join(abs, name), `${rel}/${name}`)
        }
        return
      }
      if (!st.isFile()) throw new Error(`Unsupported output file type: ${rel}`)
      totalBytes += st.size
      if (totalBytes > maxBytes)
        throw new Error(`Artifact exceeds maxArtifactBytes (${String(maxBytes)}): ${rel}`)
      const buf = readFileSync(abs)
      files.push({
        path: rel,
        blob: this.putBlob(buf),
        mode: st.mode & 0o777,
        bytes: buf.length,
      })
    }

    const normalized = outputs.map(relPath)
    const declared = new Set<string>()
    for (const out of normalized) {
      if (declared.has(out)) throw new Error('Duplicate output: ' + out)
      declared.add(out)
      for (let parent = dirname(out); parent !== '.'; parent = dirname(parent)) {
        if (normalized.includes(parent)) throw new Error('Overlapping outputs: ' + out)
        if (lstatSync(join(dir, parent)).isSymbolicLink()) throw new Error('Symlink output ancestor: ' + parent)
      }
      const abs = join(dir, out)
      if (!existsSync(abs)) throw new Error(`Declared output is missing: ${out}`)
      walk(abs, out)
    }

    files.sort((a, b) => a.path.localeCompare(b.path))
    return this.putJson({
      kind,
      outputs: normalized,
      files,
    } satisfies ArtifactManifest)
  }

  captureEntireDirectory(
    dir: string,
    maxBytes: number,
    kind: ArtifactManifest['kind'] = 'artifact',
  ): string {
    const top = existsSync(dir) ? readdirSync(dir).sort() : []
    if (!top.length) {
      return this.putJson({ kind, outputs: [], files: [] } satisfies ArtifactManifest)
    }
    return this.captureDirectory(dir, top, maxBytes, kind)
  }

  composeArtifacts(sources: readonly { owner: string; ref: string }[]): string {
    const owners = new Map<string, string>()
    const files: ArtifactManifest['files'] = []
    for (const { owner, ref } of sources) {
      for (const entry of this.readJson(ref, artifactManifest).files) {
        const path = relPath(entry.path)
        const previous = owners.get(path)
        if (previous) throw new Error(`Artifact path collision at "${path}": ${previous} and ${owner}`)
        owners.set(path, owner)
        files.push({ ...entry, path })
      }
    }
    for (const [path, owner] of owners) {
      for (let parent = dirname(path); parent !== '.'; parent = dirname(parent)) {
        const previous = owners.get(parent)
        if (previous) {
          throw new Error(`Artifact path collision: "${parent}" (${previous}) contains "${path}" (${owner})`)
        }
      }
    }
    files.sort((a, b) => a.path.localeCompare(b.path))
    return this.putJson({ kind: 'artifact', outputs: files.map((entry) => entry.path), files } satisfies ArtifactManifest)
  }

  materialize(ref: string, destDir: string): ArtifactManifest {
    const manifest = this.readJson(ref, artifactManifest)
    mkdirSync(destDir, { recursive: true })
    for (const entry of manifest.files) {
      const target = join(destDir, relPath(entry.path))
      mkdirSync(dirname(target), { recursive: true })
      writeFileSync(target, this.readBlob(entry.blob))
      chmodSync(target, entry.mode || 0o644)
    }
    return manifest
  }

  readArtifactTextFiles(ref: string, maxInlineBytes = 32_768): {
    inlined: Record<string, string>
    omitted: { path: string; bytes: number }[]
  } {
    const manifest = this.readJson(ref, artifactManifest)
    const inlined: Record<string, string> = {}
    const omitted: { path: string; bytes: number }[] = []
    let used = 0
    for (const entry of manifest.files) {
      if (used + entry.bytes <= maxInlineBytes && entry.bytes <= 16_384) {
        const buf = this.readBlob(entry.blob)
        if (!buf.includes(0)) {
          inlined[entry.path] = buf.toString('utf8')
          used += entry.bytes
          continue
        }
      }
      omitted.push({ path: entry.path, bytes: entry.bytes })
    }
    return { inlined, omitted }
  }

  createRun(p: { id: string; name: string; configRef: string; methodRef: string }) {
    this.assertWritable()
    this.db
      .prepare(
        'INSERT INTO runs(id, name, configRef, methodRef, started, verdict) VALUES(?, ?, ?, ?, ?, ?)',
      )
      .run(p.id, p.name, p.configRef, p.methodRef, Date.now(), 'running')
  }

  setRunRoot(runId: string, rootNodeId: string) {
    this.assertWritable()
    this.db.prepare('UPDATE runs SET rootNodeId=? WHERE id=?').run(rootNodeId, runId)
  }

  finishRun(runId: string, verdict: 'pass' | 'fail' | 'error' | 'completed', error: string | null = null) {
    this.assertWritable()
    this.db
      .prepare('UPDATE runs SET ended=?, verdict=?, error=? WHERE id=?')
      .run(Date.now(), verdict, error, runId)
  }

  getRun(runId: string) {
    const row = this.db.prepare('SELECT * FROM runs WHERE id=?').get(runId) as
      | { id: string; name: string; configRef: string; methodRef: string; rootNodeId: string | null; started: number; ended: number | null; verdict: string; error: string | null }
      | undefined
    if (!row) throw new Error(`Unknown run: ${runId}`)
    return row
  }

  saveNode(node: TaskNode) {
    this.assertWritable()
    this.db.prepare(`
      INSERT INTO nodes(id, runId, parentId, depth, key, state, kind, revision, data) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)
      ON CONFLICT(id) DO UPDATE SET state=excluded.state, kind=excluded.kind, revision=excluded.revision, data=excluded.data
    `).run(node.id, node.runId, node.parentId, node.depth, node.key, node.state, node.kind, node.revision, JSON.stringify(node))
  }

  getNode(id: string): TaskNode {
    const row = this.db.prepare('SELECT data FROM nodes WHERE id=?').get(id) as { data: string } | undefined
    if (!row) throw new Error(`Unknown node: ${id}`)
    return JSON.parse(row.data) as TaskNode
  }

  listNodes(runId: string): TaskNode[] {
    const rows = this.db.prepare('SELECT data FROM nodes WHERE runId=? ORDER BY depth ASC, rowid ASC').all(runId) as { data: string }[]
    return rows.map((r) => JSON.parse(r.data) as TaskNode)
  }

  saveSession(s: {
    id: string; runId: string; nodeId: string; role: SessionRole; provider: string; model: string
    prompt: string; assignment: string; tools: unknown[]; traceRef: string | null
    outcome: string; error: string | null; failureCode?: string; started: number; ended: number | null
  }) {
    this.assertWritable()
    this.db.prepare(`
      INSERT INTO sessions(id, runId, nodeId, role, provider, model, prompt, assignment, toolsJson, traceRef, outcome, error, failureCode, started, ended)
      VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      ON CONFLICT(id) DO UPDATE SET
        traceRef=excluded.traceRef, outcome=excluded.outcome, error=excluded.error, failureCode=excluded.failureCode, ended=excluded.ended
    `).run(s.id, s.runId, s.nodeId, s.role, s.provider, s.model, s.prompt, s.assignment, JSON.stringify(s.tools), s.traceRef, s.outcome, s.error, s.failureCode ?? null, s.started, s.ended)
  }

  listSessions(runId: string) {
    return this.db.prepare('SELECT * FROM sessions WHERE runId=? ORDER BY started ASC, rowid ASC').all(runId) as {
      id: string; runId: string; nodeId: string; role: SessionRole; provider: string; model: string
      prompt: string; assignment: string; toolsJson: string; traceRef: string | null
      outcome: string; error: string | null; failureCode?: string | null; started: number; ended: number | null
    }[]
  }

  sessionUsage(runId: string) {
    return this.db.prepare(`
      SELECT s.id, s.nodeId, s.role, s.outcome, count(r.id) requests,
             coalesce(sum(r.totalTokens), 0) knownTokens,
             count(r.id) - count(r.totalTokens) unknownRequests,
             coalesce(sum(coalesce(r.totalTokens, r.reservedTokens)), 0) committedTokens
      FROM sessions s LEFT JOIN requests r ON r.sessionId=s.id AND r.runId=s.runId
      WHERE s.runId=? GROUP BY s.id ORDER BY s.started, s.rowid
    `).all(runId) as (ReturnType<Store['runUsage']> & { id: string; nodeId: string; role: SessionRole; outcome: string })[]
  }

  runUsage(runId: string) {
    return this.db.prepare(`
      SELECT count(*) requests, coalesce(sum(totalTokens), 0) knownTokens,
             coalesce(sum(totalTokens IS NULL), 0) unknownRequests,
             coalesce(sum(coalesce(totalTokens, reservedTokens)), 0) committedTokens
      FROM requests WHERE runId=?
    `).get(runId) as { requests: number; knownTokens: number; unknownRequests: number; committedTokens: number }
  }
}

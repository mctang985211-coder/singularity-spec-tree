import { chmod, lstat, mkdir, readFile, readdir, rename, rm, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { randomUUID } from 'node:crypto'

async function perform(req) {
  const p = req.path
  if (typeof p !== 'string' || !p) throw new Error('Expected a nonempty file path')
  if (req.operation === 'list_dir')
    return {
      entries: (await readdir(p, { withFileTypes: true }))
        .sort((a, b) => a.name.localeCompare(b.name))
        .map((e) => ({
          name: e.name,
          kind: e.isDirectory() ? 'directory' : e.isFile() ? 'file' : 'other',
        })),
    }
  if (req.operation === 'read_file') {
    const start = req.startLine ?? 1,
      end = req.endLine ?? Number.MAX_SAFE_INTEGER,
      max = req.maxBytes ?? 32_768
    if (!Number.isSafeInteger(start) || start < 1 || !Number.isSafeInteger(end) || end < start)
      throw new Error('Expected a positive inclusive line range')
    if (!Number.isSafeInteger(max) || max < 1 || max > 64 * 1024)
      throw new Error('maxBytes must be between 1 and 65536')
    if (!(await lstat(p)).isFile()) throw new Error('Reading requires a regular file')
    const src = await readFile(p, 'utf8'),
      lines = src.split('\n')
    if (src.endsWith('\n') || !src.length) lines.pop()
    const sel = lines.slice(start - 1, end)
    let text =
      sel.join('\n') + (sel.length && (end < lines.length || src.endsWith('\n')) ? '\n' : '')
    const buf = Buffer.from(text)
    let lim = Math.min(max, buf.length)
    while (lim < buf.length && lim > 0 && (buf[lim] & 0xc0) === 0x80) lim--
    text = buf.subarray(0, lim).toString('utf8')
    const shown = text.length ? text.split('\n').length - (text.endsWith('\n') ? 1 : 0) : 0
    return {
      text,
      startLine: start,
      endLine: start + shown - 1,
      totalLines: lines.length,
      truncated: lim < buf.length || end < lines.length,
    }
  }
  if (req.operation === 'write_file') {
    if (typeof req.content !== 'string') throw new Error('Expected string content')
    const ex = await lstat(p).catch((e) => (e.code === 'ENOENT' ? undefined : Promise.reject(e)))
    if (ex && !ex.isFile()) throw new Error('Writing requires a regular file')
    await mkdir(dirname(p), { recursive: true })
    await writeFile(p, req.content, { flag: req.overwrite === false ? 'wx' : 'w' })
    return { writtenBytes: Buffer.byteLength(req.content) }
  }
  if (req.operation === 'edit_file') {
    if (typeof req.oldText !== 'string' || !req.oldText.length || typeof req.newText !== 'string')
      throw new Error('Expected nonempty oldText and string newText')
    const st = await lstat(p)
    if (!st.isFile()) throw new Error('Editing requires a regular file')
    const src = await readFile(p, 'utf8'),
      i = src.indexOf(req.oldText)
    if (i < 0 || src.indexOf(req.oldText, i + 1) !== -1)
      throw new Error('Exact edit requires exactly one match')
    const content = src.slice(0, i) + req.newText + src.slice(i + req.oldText.length)
    const tmp = join(dirname(p), '.fs-op-' + randomUUID())
    try {
      await writeFile(tmp, content, { flag: 'wx', mode: st.mode & 0o777 })
      await chmod(tmp, st.mode & 0o777)
      await rename(tmp, p)
    } finally {
      await rm(tmp, { force: true })
    }
    return { writtenBytes: Buffer.byteLength(content) }
  }
  throw new Error('Unknown file operation')
}

try {
  const chunks = []
  for await (const c of process.stdin) chunks.push(c)
  process.stdout.write(
    JSON.stringify(await perform(JSON.parse(Buffer.concat(chunks).toString('utf8')))) + '\n',
  )
} catch (error) {
  process.stderr.write(String(error) + '\n')
  process.exitCode = 1
}

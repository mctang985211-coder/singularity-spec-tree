import { ToolArgsError, type ToolDefinition } from '@deepseek-ai/dsh-tools'
import { z } from 'zod'
import { tool } from './llm.ts'
import { artifactManifest, relPath } from './schema.ts'
import type { Store } from './store.ts'

const ReadInputFileArgs = z.strictObject({
  path: z.string().min(1),
  startLine: z.number().int().positive().default(1),
  endLine: z.number().int().positive().optional(),
  byteOffset: z.number().int().nonnegative().default(0),
})

export function readPlannerFileTool(store: Store, inputsRef: string, interfaceRef: string | null): ToolDefinition {
  return tool(
    'read_input_file',
    'Read omitted UTF-8 text under /input or /interface. Use absolute paths to disambiguate. Lines are 1-based, endLine inclusive, default 200 lines. At most 16 KiB per page. Repeat the same line range with byteOffset=nextByteOffset for more. Relative paths search inputs first.',
    ReadInputFileArgs,
    (args) => {
      const mount = /^\/(input|interface)\/(.*)$/u.exec(args.path)
      if (!mount && args.path.startsWith('/')) {
        throw new ToolArgsError(['Planner can only read text under /input or /interface'])
      }
      let target: string
      try {
        target = relPath(mount?.[2] ?? args.path)
      } catch {
        throw new ToolArgsError(['Use a listed file path under /input or /interface'])
      }
      const lookup = (ref: string | null) =>
        ref ? store.readJson(ref, artifactManifest).files.find((f) => f.path === target) : undefined
      const entry = mount?.[1] === 'input' ? lookup(inputsRef)
        : mount?.[1] === 'interface' ? lookup(interfaceRef)
          : lookup(inputsRef) ?? lookup(interfaceRef)
      if (!entry) throw new ToolArgsError([`File not found in /input or /interface: ${target}`])
      const bytes = store.readBlob(entry.blob)
      let text: string
      try {
        if (bytes.includes(0)) throw new Error('contains a null byte')
        text = new TextDecoder('utf-8', { fatal: true }).decode(bytes)
      } catch {
        throw new ToolArgsError([`Planner file is not UTF-8 text: ${target}`])
      }
      const lines = text.split('\n')
      const end = Math.min(lines.length, args.endLine ?? args.startLine + 199)
      if (end < args.startLine) throw new ToolArgsError(['Invalid line range'])
      const range = Buffer.from(lines.slice(args.startLine - 1, end).join('\n'))
      const continuation = (index: number) => (range[index] & 0xc0) === 0x80
      if (args.byteOffset > range.length || continuation(args.byteOffset)) {
        throw new ToolArgsError(['Use a byteOffset returned by the previous page'])
      }
      let stop = Math.min(range.length, args.byteOffset + 16_384)
      while (continuation(stop)) stop--
      return {
        path: target, startLine: args.startLine, endLine: end, totalLines: lines.length,
        text: range.toString('utf8', args.byteOffset, stop),
        ...(stop < range.length ? { nextByteOffset: stop } : {}),
      }
    },
    true,
  )
}

export function readVerifierFiles(dir: string, store: Store, maxBytes: number): Record<string, string> {
  return readTextBundle(dir, store, maxBytes, 'verifier')
}

export function readTextBundle(dir: string, store: Store, maxBytes: number, kind: 'method' | 'verifier') {
  const ref = store.captureEntireDirectory(dir, maxBytes, kind)
  const decoder = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true })
  return Object.fromEntries(store.readJson(ref, artifactManifest).files.map(({ path, blob }) => {
    if (relPath(path) !== path) throw new Error(`Invalid file path: ${path}`)
    try {
      return [path, decoder.decode(store.readBlob(blob))]
    } catch (cause) {
      throw new Error(`${kind === 'method' ? 'Method' : 'Root verifier'} file must be UTF-8 text: ${path}`, { cause })
    }
  }))
}

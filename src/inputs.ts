import { ToolArgsError, type ToolDefinition } from '@deepseek-ai/dsh-tools'
import { z } from 'zod'
import { tool } from './llm.ts'
import { artifactManifest, relPath } from './schema.ts'
import type { Store } from './store.ts'

const ReadInputFileArgs = z.strictObject({
  path: z.string().min(1),
  startLine: z.number().int().positive().default(1),
  endLine: z.number().int().positive().optional(),
})

export function readPlannerFileTool(store: Store, inputsRef: string, interfaceRef: string | null): ToolDefinition {
  return tool(
    'read_input_file',
    'Read a text file by its /input/ or /interface/ path, or by a relative path. Candidate and upstream artifacts do not exist during planning.',
    ReadInputFileArgs,
    (args) => {
      const mount = /^\/(input|interface)\/(.*)$/u.exec(args.path)
      if (!mount && args.path.startsWith('/')) {
        throw new ToolArgsError(['Planner can only read text under /input or /interface'])
      }
      const target = relPath(mount?.[2] ?? args.path)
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
      return { path: target, startLine: args.startLine, endLine: end, totalLines: lines.length, text: lines.slice(args.startLine - 1, end).join('\n') }
    },
    true,
  )
}

export function readVerifierFiles(dir: string, store: Store, maxBytes: number): Record<string, string> {
  const ref = store.captureEntireDirectory(dir, maxBytes, 'verifier')
  const decoder = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true })
  return Object.fromEntries(store.readJson(ref, artifactManifest).files.map(({ path, blob }) => {
    try {
      return [path, decoder.decode(store.readBlob(blob))]
    } catch (cause) {
      throw new Error(`Root verifier file must be UTF-8 text: ${path}`, { cause })
    }
  }))
}

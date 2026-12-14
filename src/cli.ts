import { readFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { z } from 'zod'
import { boot } from './boot.ts'
import { partitionFeedback } from './contribution.ts'
import { SpecTreeEngine, type SpecTreeRunResult } from './engine.ts'
import { writeSftJsonl } from './export.ts'
import { readVerifierFiles } from './inputs.ts'
import { createDshRunner } from './llm.ts'
import { paretoCandidateSummary } from './pareto.ts'
import { comparePairedMethodRuns, proposeMethod } from './rsi.ts'
import { configuredBackend } from './sandbox-exec.ts'
import { caseDefinition, methodBundle, runConfig, verifierReceipt } from './schema.ts'
import { Store } from './store.ts'
import { Transport } from './transport.ts'

function flagValue(args: string[], flag: string): string | undefined {
  const idx = args.indexOf(flag)
  if (idx < 0) return undefined
  const val = args[idx + 1]
  if (!val) throw new Error(`Missing value for ${flag}`)
  return val
}

async function cmdRun(args: string[]) {
  const casePath = args[0]
  if (!casePath) throw new Error('Usage: spec-tree run <case.json> [--out <dir>] [--mode spec-tree|leaf-only]')
  const absCase = resolve(casePath)
  const baseDir = dirname(absCase)
  const spec = caseDefinition.parse(JSON.parse(readFileSync(absCase, 'utf8')))
  const mode = flagValue(args, '--mode') ?? 'spec-tree'
  if (mode !== 'spec-tree' && mode !== 'leaf-only') {
    throw new Error(`Invalid --mode "${mode}": expected spec-tree or leaf-only`)
  }
  const outDir = resolve(flagValue(args, '--out') ?? join('runs', `${spec.name}-${mode}-${String(Date.now())}`))
  const sandbox = configuredBackend(flagValue(args, '--exec-bridge'))
  const store = new Store(outDir)
  const config = {
    ...spec.config,
    maxDepth: mode === 'leaf-only' ? 0 : spec.config.maxDepth,
  }
  const runtime = await boot()
  const transport = new Transport(runtime.ctx, store)
  try {
    const inputsRef = store.captureEntireDirectory(
      resolve(baseDir, spec.inputsDir),
      config.maxArtifactBytes,
      'artifact',
    )
    const verifierFiles = readVerifierFiles(
      resolve(baseDir, spec.verifier.dir),
      store,
      config.maxArtifactBytes,
    )
    const engine = new SpecTreeEngine({
      store,
      runner: createDshRunner(runtime.ctx, transport),
      config,
      method: spec.method,
      sandbox,
    })
    const result = await engine.run({
      name: `${spec.name}:${mode}`,
      goal: spec.goal,
      outputs: spec.outputs,
      inputsRef,
      rootFeedback: spec.feedback,
      rootVerifier: {
        command: spec.verifier.command,
        files: verifierFiles,
        timeoutMs: spec.verifier.timeoutMs,
      },
    })
    printResult(outDir, result)
  } finally {
    transport.dispose()
    store.close()
    await runtime.dispose()
  }
}

function printResult(outDir: string, result: SpecTreeRunResult) {
  console.log(
    JSON.stringify(
      {
        storeDir: outDir,
        runId: result.runId,
        verdict: result.verdict,
        ...(result.rootReceipt?.reward !== undefined ? { reward: result.rootReceipt.reward } : {}),
        ...(result.rootReceipt?.metrics !== undefined ? { metrics: result.rootReceipt.metrics } : {}),
        usage: result.usage,
        nodes: result.nodes.map((n) => ({
          key: n.key,
          depth: n.depth,
          kind: n.kind,
          state: n.state,
          revision: n.revision,
          dependsOn: n.dependsOn,
        })),
        error: result.error,
      },
      null,
      2,
    ),
  )
  if (result.verdict !== 'pass') process.exitCode = 1
}

async function cmdResume(args: string[]) {
  const [storeDir, runId] = args
  if (!storeDir || !runId) throw new Error('Usage: spec-tree resume <store-dir> <run-id> [--exec-bridge <url>]')
  const sandbox = configuredBackend(flagValue(args, '--exec-bridge'))
  const outDir = resolve(storeDir)
  const store = new Store(outDir)
  try {
    const run = store.getRun(runId)
    const config = store.readJson(run.configRef, runConfig)
    const method = store.readJson(run.methodRef, methodBundle)
    const runtime = await boot()
    const transport = new Transport(runtime.ctx, store)
    try {
      const engine = new SpecTreeEngine({ store, runner: createDshRunner(runtime.ctx, transport), config, method, sandbox })
      printResult(outDir, await engine.resume(runId))
    } finally {
      transport.dispose()
      await runtime.dispose()
    }
  } finally {
    store.close()
  }
}

function cmdExportSft(args: string[]) {
  const [storeDir, runId] = args
  if (!storeDir || !runId) {
    throw new Error('Usage: spec-tree export-sft <store-dir> <run-id> [--out file.jsonl] [--eligible-only]')
  }
  const outPath = resolve(flagValue(args, '--out') ?? join(storeDir, `${runId}.sft.jsonl`))
  const eligibleOnly = args.includes('--eligible-only')
  const store = Store.openReadOnly(resolve(storeDir))
  try {
    const stats = writeSftJsonl(store, [runId], outPath, { eligibleOnly })
    console.log(JSON.stringify({ outPath, ...stats }, null, 2))
  } finally {
    store.close()
  }
}

function cmdInspect(args: string[]) {
  const [storeDir, runId] = args
  if (!storeDir || !runId) throw new Error('Usage: spec-tree inspect <store-dir> <run-id>')
  const store = Store.openReadOnly(resolve(storeDir))
  try {
    const run = store.getRun(runId)
    const nodes = store.listNodes(runId)
    const usage = store.runUsage(runId)
    const rootNode = run.rootNodeId ? nodes.find((n) => n.id === run.rootNodeId) : undefined
    const rootReceipt = rootNode?.receiptRef ? store.readJson(rootNode.receiptRef, verifierReceipt) : undefined
    console.log(
      JSON.stringify(
        {
          run,
          ...(rootReceipt?.reward !== undefined ? { reward: rootReceipt.reward } : {}),
          ...(rootReceipt?.metrics !== undefined ? { metrics: rootReceipt.metrics } : {}),
          usage,
          partitions: partitionFeedback(nodes, store.sessionUsage(runId)),
          nodes: nodes.map((n) => ({
            id: n.id,
            parentId: n.parentId,
            depth: n.depth,
            key: n.key,
            kind: n.kind,
            state: n.state,
            revision: n.revision,
            dependsOn: n.dependsOn,
            outputs: n.outputs,
            rationale: n.rationale,
            error: n.error,
          })),
        },
        null,
        2,
      ),
    )
  } finally {
    store.close()
  }
}

async function cmdRsiPropose(args: string[]) {
  const frontierPath = flagValue(args, '--frontier')
  const pos: string[] = []
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--frontier') {
      i++
      continue
    }
    pos.push(args[i])
  }
  const [storeDir, developmentRun, targetRole, ...additional] = pos
  if (pos.length < 3 || (targetRole !== 'worker' && targetRole !== 'planner')) {
    throw new Error(
      'Usage: spec-tree rsi-propose <store-dir> <development-run> <worker|planner> [more-development-runs...] [--frontier <frontier.json>]',
    )
  }
  const rawFrontier = frontierPath ? (JSON.parse(readFileSync(resolve(frontierPath), 'utf8')) as unknown) : undefined
  const frontier =
    rawFrontier === undefined
      ? undefined
      : Array.isArray(rawFrontier)
        ? z.array(paretoCandidateSummary).parse(rawFrontier)
        : z.object({
          frontier: z.array(paretoCandidateSummary),
          dominated: z.array(paretoCandidateSummary).default([]),
        }).transform(({ frontier, dominated }) => [...frontier, ...dominated]).parse(rawFrontier)
  const store = new Store(resolve(storeDir))
  try {
    const run = store.getRun(developmentRun)
    const config = store.readJson(run.configRef, runConfig)
    const baseMethod = store.readJson(run.methodRef, methodBundle)
    const runtime = await boot()
    const transport = new Transport(runtime.ctx, store)
    try {
      const proposal = await proposeMethod({
        store,
        runner: createDshRunner(runtime.ctx, transport),
        config,
        baseMethod,
        runIds: [developmentRun, ...additional],
        targetRole,
        ...(frontier ? { frontier } : {}),
      })
      const candidateRef = store.putJson(proposal.candidate)
      console.log(
        JSON.stringify(
          {
            ...proposal,
            baseMethodRef: run.methodRef,
            candidateRef,
            usage: store.runUsage(proposal.runId),
          },
          null,
          2,
        ),
      )
    } finally {
      transport.dispose()
      await runtime.dispose()
    }
  } finally {
    store.close()
  }
}

function cmdRsiEvaluate(args: string[]) {
  if (!args.length || args.length % 4) {
    throw new Error('Usage: spec-tree rsi-evaluate (<baseline-store> <baseline-run> <candidate-store> <candidate-run>)+')
  }
  const stores = new Map<string, Store>()
  function arm(index: number) {
    const dir = resolve(args[index])
    let store = stores.get(dir)
    if (!store) {
      store = Store.openReadOnly(dir)
      stores.set(dir, store)
    }
    return { store, runId: args[index + 1] }
  }
  try {
    const pairs = []
    for (let i = 0; i < args.length; i += 4) {
      pairs.push({ baseline: arm(i), candidate: arm(i + 2) })
    }
    console.log(JSON.stringify(comparePairedMethodRuns(pairs), null, 2))
  } finally {
    for (const store of stores.values()) store.close()
  }
}

async function main() {
  const [cmd, ...rest] = process.argv.slice(2)
  if (cmd === 'run') await cmdRun(rest)
  else if (cmd === 'resume') await cmdResume(rest)
  else if (cmd === 'export-sft') cmdExportSft(rest)
  else if (cmd === 'inspect') cmdInspect(rest)
  else if (cmd === 'rsi-propose') await cmdRsiPropose(rest)
  else if (cmd === 'rsi-evaluate') cmdRsiEvaluate(rest)
  else throw new Error('Usage: spec-tree <run|resume|export-sft|inspect|rsi-propose|rsi-evaluate> ...')
}

main().catch((cause: unknown) => {
  console.error(cause)
  process.exitCode = 1
})

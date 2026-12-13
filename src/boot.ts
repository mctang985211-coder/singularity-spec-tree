import {
  boot as bootNative,
  createRuntimeResolution,
  loadProfileDirectory,
  PluginPackages,
  readProfilePatches,
} from '@deepseek-ai/dsh-app-boot'
import { createLaunchEnvironmentSnapshot } from '@deepseek-ai/dsh-launch-environment'
import { INSTALL_ANCHOR } from '@deepseek-ai/dsh/profile-boot'
import { copyFile, mkdtemp, rm, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { attributedFetch } from './transport.ts'

export type BootOptions = {
  baseURL?: string
  apiKey?: string
  plannerRLBaseURL?: string
  plannerRLApiKey?: string
  stateDirectory?: string
}

let booting = false

export async function boot(options: BootOptions = {}) {
  if (booting) throw new Error('Only one DSH profile per process is supported')
  const apiKey = options.apiKey ?? process.env.SINGULARITY_SPIKE_API_KEY
  if (!apiKey) throw new Error('SINGULARITY_SPIKE_API_KEY is required')
  const baseURL = options.baseURL ?? process.env.SINGULARITY_SPIKE_BASE_URL
  if (!baseURL) throw new Error('SINGULARITY_SPIKE_BASE_URL is required')
  const plannerRLBaseURL = options.plannerRLBaseURL ?? process.env.SINGULARITY_PLANNER_RL_BASE_URL
  booting = true
  await using lifetime = new AsyncDisposableStack()
  lifetime.defer(() => {
    booting = false
  })
  const home = await mkdtemp(join(options.stateDirectory ?? tmpdir(), 'spec-tree-dsh-'))
  lifetime.defer(() => rm(home, { recursive: true }))
  const prev = process.env.DSH_HOME
  lifetime.defer(() => {
    if (prev === undefined) delete process.env.DSH_HOME
    else process.env.DSH_HOME = prev
  })
  process.env.DSH_HOME = home
  const src = fileURLToPath(new URL('..', import.meta.url))
  const dir = await mkdtemp(join(home, 'profile-'))
  await Promise.all([
    copyFile(join(src, 'package.json'), join(dir, 'package.json')),
    copyFile(join(src, 'cordis.patch.yml'), join(dir, 'cordis.patch.yml')),
    symlink(join(src, 'node_modules'), join(dir, 'node_modules'), 'dir'),
  ])
  const profile = loadProfileDirectory('spec-tree', dir, INSTALL_ANCHOR)
  if (profile.skippedBundles.length) throw new Error('DSH skipped required bundles')
  const root = join(dir, 'cordis.yml')
  await writeFile(root, '[]\n')
  const routes = {
    baseURL,
    ...(plannerRLBaseURL ? { plannerRLBaseURL } : {}),
  }
  const rlKey = options.plannerRLApiKey ?? process.env.SINGULARITY_PLANNER_RL_API_KEY
  const profileContext = {
    name: profile.name,
    dir,
    patchPath: profile.patchPath,
    installAnchor: INSTALL_ANCHOR,
    cwd: process.cwd(),
    home,
    startedBundles: profile.layers.map((l) => l.packageName),
    overlays: [],
    telemetryDisabledEnv: process.env.DSH_TELEMETRY_DISABLED,
  }
  const env = createLaunchEnvironmentSnapshot([
    {
      source: 'process',
      values: {
        DSH_HOME: home,
        SINGULARITY_SPIKE_API_KEY: apiKey,
        SINGULARITY_SPIKE_BASE_URL: routes.baseURL,
        ...(routes.plannerRLBaseURL ? { SINGULARITY_PLANNER_RL_BASE_URL: routes.plannerRLBaseURL } : {}),
        ...(rlKey ? { SINGULARITY_PLANNER_RL_API_KEY: rlKey } : {}),
      },
    },
  ])
  const patches = readProfilePatches('spec-tree', profileContext, profile)
  if (!routes.plannerRLBaseURL) {
    for (const patch of patches) {
      for (const entry of patch.insert ?? []) {
        if (entry.id !== 'llm-pi-ai') continue
        const cfg = entry.config as { providers?: Record<string, unknown> } | undefined
        if (cfg?.providers) delete cfg.providers['singularity-planner-rl']
      }
    }
  }
  const resolution = await createRuntimeResolution({ installAnchor: INSTALL_ANCHOR, profile, home })
  const ctx = await bootNative(
    'spec-tree',
    root,
    patches,
    async (host) => {
      host.provide('profileContext', profileContext)
      host.provide('launchEnvironment', env)
      host.provide('llmPiAiFetch', attributedFetch)
      await host.plugin(PluginPackages, { resolution })
    },
  )
  lifetime.defer(() => ctx.fiber.dispose())
  const owner = lifetime.move()
  return { ctx, routes, dispose: () => owner.disposeAsync() }
}

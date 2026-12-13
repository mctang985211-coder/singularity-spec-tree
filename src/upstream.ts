import { mkdirSync } from 'node:fs'
import { join } from 'node:path'
import { artifactManifest, relPath, type TaskNode } from './schema.ts'
import type { Store } from './store.ts'

export type UpstreamContract = Pick<TaskNode, 'goal' | 'outputs'> & {
  path: string
  childPath?: string
}

export function inheritedKey(consumerDepth: number, siblingKey: string): string {
  return `${String(consumerDepth)}/${siblingKey}`
}

export function ancestorContext(store: Store, nodeId: string) {
  let context = ''
  let parentId = store.db.prepare('SELECT parentId FROM nodes WHERE id=?').get(nodeId)?.parentId
  while (parentId) {
    const ancestor = store.getNode(String(parentId))
    if (ancestor.discoveredFacts) {
      context += `\n\nWorker report at depth ${String(ancestor.depth)} (verify locally):\n${ancestor.discoveredFacts}`
    }
    if (ancestor.depth === 0 && !ancestor.children.includes(nodeId)) {
      context += '\n\nOverall public goal:\n' + ancestor.goal
    }
    parentId = ancestor.parentId
  }
  return context
}

function dependencies(store: Store, node: TaskNode, forChildren: boolean) {
  const contracts: { path: string; childPath?: string; sibling: TaskNode }[] = []
  for (let consumer = node; consumer.parentId; ) {
    const parent = store.getNode(consumer.parentId)
    if (consumer.dependsOn.length) {
      const siblings = parent.children.map((id) => store.getNode(id))
      for (const key of consumer.dependsOn) {
        const sibling = siblings.find((other) => other.key === key)
        if (!sibling) throw new Error(`Missing sibling contract "${key}" for ${consumer.key}`)
        const childPath = `/inherited/${inheritedKey(consumer.depth, key)}`
        const mount = consumer.id === node.id && !forChildren
          ? { path: `/upstream/${key}`, childPath }
          : { path: childPath }
        contracts.push({ ...mount, sibling })
      }
    }
    consumer = parent
  }
  return contracts
}

export function upstreamContracts(store: Store, node: TaskNode, forChildren = false): UpstreamContract[] {
  return dependencies(store, node, forChildren).map(({ sibling, ...mount }) =>
    ({ ...mount, goal: sibling.goal, outputs: sibling.outputs }))
}

export function workerMounts(store: Store, node: TaskNode) {
  const mounts = dependencies(store, node, false)
  for (const id of node.children) {
    const sibling = store.getNode(id)
    mounts.push({ path: '/children/' + sibling.key, sibling })
  }
  return mounts.map(({ path, sibling }) => {
    const { id, goal, deliveryRef, receiptRef, revision, handoffNote, state } = sibling
    if (state !== 'passed' || !deliveryRef || !receiptRef) throw new Error('Unverified mount ' + path)
    const files = store.readJson(deliveryRef, artifactManifest).files.map((file) => file.path)
    return { path, id, deliveryRef, receiptRef, revision, goal, handoffNote, files }
  })
}

export function inheritedPlaceholders(contracts: readonly UpstreamContract[]): string[] {
  const prefix = '/inherited/'
  return contracts.filter(({ path }) => path.startsWith(prefix)).map(({ path }) => path.slice(prefix.length))
}

export function checkChildMounts(
  child: Pick<TaskNode, 'goal' | 'key' | 'dependsOn'>,
  inherited: readonly string[],
) {
  const allowed = [
    ...inherited.map((key) => '/inherited/' + key),
    ...child.dependsOn.map((key) => '/upstream/' + key),
  ]
  for (const match of child.goal.matchAll(/(?<![\w/])\/(?:inherited\/\d+|upstream)\/[\w.-]+/gu)) {
    const mount = match[0].replace(/\.+$/u, '')
    if (!allowed.includes(mount)) {
      throw new Error(`Child ${child.key} references unavailable mount ${mount}. Static inputs remain under /input. Available dependency mounts: ${JSON.stringify(allowed)}. Declare direct siblings in dependsOn.`)
    }
  }
}

export function materializeUpstreams(
  store: Store,
  dir: string,
  refs?: Readonly<Record<string, string>>,
  placeholders?: readonly string[],
): void {
  mkdirSync(dir, { recursive: true })
  for (const key of placeholders ?? []) mkdirSync(join(dir, relPath(key)), { recursive: true })
  for (const [key, ref] of Object.entries(refs ?? {})) store.materialize(ref, join(dir, relPath(key)))
}

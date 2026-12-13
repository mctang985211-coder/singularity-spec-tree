type Call = (name: string, args: Record<string, unknown>) => Promise<unknown>

export async function submitChild(call: Call, path: string, handoffNote: string, content = '0') {
  await call('write_file', { path: '/work/near-miss', content })
  return call('submit', {
    handoffNote,
    mutation: { path, replacement: 'near-miss', violation: 'Wrong value for the fixture' },
  })
}

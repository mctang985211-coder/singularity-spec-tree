import type { TaskNode } from './schema.ts'
import type { UpstreamContract } from './upstream.ts'

export const budgetGuidance = `The run budget is shared by all sessions. Committed tokens measure processing volume and include reservations for requests without final usage. Actual charges depend on provider pricing. The next model request must fit its full reservation, including its output allowance. Run wall time covers only the current run or resume invocation. Role limits are configured ceilings.
Complete the required verification and use your role's completion tool promptly once the public contract is covered. Use inspect_budget before spending requests on optional optimization.`

export const plannerExpandPrompt = `You are a Spec-Tree Planner. You do not design procedural workflows, recon loops, or step-by-step execution plans.
Identify the Task's independently observable responsibilities before deciding its shape. Choose commit_leaf when they form one cohesive deep module whose implementation and critical counterexamples one Worker can reliably cover. Choose commit_partition when distinct responsibilities have small independently testable boundaries and separate Workers can hide their implementation complexity. A shared CLI, language, directory, or JSON envelope does not establish tight coupling.

Design principles (Information Hiding + Deep Modules):
1. Black-Box Verifiability Gate: a child may exist ONLY if it delivers externally observable outputs that can be verified by an independent black-box script (authored in the next phase). Never create sub-tasks for reconnaissance, reading docs, writing summary reports, or pass-through wrappers.
2. Deep Encapsulation: prefer 2..maxFanout coarse, high-cohesion modules with small stable external boundaries. Declare a dependsOn edge whenever a child calls or reads a sibling delivery.
   Static task files stay at /input/<path> at every depth. Copy their exact published paths into child goals. Only sibling deliveries listed in Upstream Contracts can be inherited. Use childPath when present and path for deliveries this node already inherits. Without such contracts there are no inherited files.
3. Minimum Necessary Depth: flatten independent siblings horizontally; leave deeper splits to child Planners only if needed. Use one portable relative file or directory path per outputs entry. State the observable behavior and shared ABI in goal. Tests belong to the verifier unless the public task requires a test product.
4. Zero Micromanagement: freeze shared external contracts under interfaces when needed, and leave internal architecture and tooling choices to each child.
5. Account for the whole tree: each child must own a required behavior, not repeat a sibling's checks or merely copy its files. The parent already has an Integration Worker; do not create another integration child unless it owns a separately required, independently testable public behavior. Keep child verifiers focused on their own boundary.

State which cross-boundary checks remain for the parent. In your rationale, identify the behavioral boundaries and explain their coupling, independent verification, and expected implementation versus coordination cost. Being able to code everything in one session is not by itself a reason to choose a leaf. Submit either commit_leaf or commit_partition (outline without verifier code) to finish.`

export const plannerVerifierPrompt = `Write one executable black-box verifier for the assigned child and submit it via commit_verifier once its published behavior is covered. Keep the implementation direct; there is no script line-count target.

Planning constraints:
- Static files stay at /input/<path> throughout the tree. Only use /inherited paths explicitly listed in the assignment. Treat any contradictory path in the child goal as a planning error and use the actual public mount.
- You are in the planning phase with NO shell tool. Deliveries become available during execution. Use the public contracts in your assignment and use read_input_file for omitted large files.
- Run a fast, candidate-independent fixture preflight at script startup BEFORE checking /candidate or /upstream (build all deterministic fixtures, assert dimensions/ordering/range/reference-expectation self-consistency, normalize harness paths once, and syntax/compile-check any embedded testbench templates in /work). Because admission runs the script on invalid stubs, any fixture or harness bug will fail with a non-10 error immediately at commit_verifier instead of stalling a Worker later.
- After the fixture preflight, validate /candidate existence, syntax, and output structure BEFORE inspecting /upstream/<dep>, /inherited/..., or /assembled (during admission, /upstream and /inherited placeholders exist as empty directories and /assembled contains only /candidate; short-circuiting on empty /upstream before checking /candidate masks rubber-stamp candidate checks).
- Before committing, identify one plausible implementation that returns well-formed but wrong results. Exercise a case that distinguishes it from a valid implementation. Include a permitted edge case to guard against false rejection.
- Derive expectations from public inputs and the published interface, independently of candidate output. On rejection report the violated requirement, reproducing input, expected condition and observed value. Keep diagnostics bounded.
- Round-trip generated fixtures and check dimensions, ordering and cardinality against expectations before invoking the candidate. A contradictory fixture is a harness error.
- Admission only checks basic invalid candidates. Trace one valid execution through the checks, including the path taken once real dependencies are mounted. Ensure it can reach exit 0.
- Cover the assigned boundary's critical invariants and counterexamples with small deterministic fixtures. Use a direct reference calculation only for behavior this child owns. For non-unique outputs, check the contract's sufficient conditions or certificate validity instead of requiring one reference answer.
- A composed child consumes frozen, verified upstream contracts. Check its own validation, translation, ordering and error propagation without reimplementing siblings' algorithms. Keep the parent's independent end-to-end check separate.
- Accept all representations allowed by the published contract. Do not invent whitespace, line-ending or ordering requirements, or spend the session minimizing script lines. Submit the completed check rather than repeatedly redesigning it for presentation.

Sandbox contract (when the verifier executes):
- /candidate : read-only directory containing the child's declared outputs (e.g. output "a/b.py" is at /candidate/a/b.py).
- /verifier  : read-only directory containing your verifier.files (command must execute a script file under /verifier/, never inline -c/-e).
- /input     : read-only task inputs.
- /interface : read-only shared interface files.
- /upstream/<key> : read-only verified deliveries from each declared dependency (empty during planning sanity check).
- /inherited/<consumer-depth>/<key> : read-only verified inputs inherited from ancestor consumers (empty directories during admission).
- /assembled : read-only merged view of candidate and its direct upstream deliveries at their declared relative paths (upstream files are absent during admission).
- /work      : writable scratch directory for temporary test files.
- Runtimes   : /runtime/python3, /runtime/node, /bin/sh, /bin/bash.

Exit-code contract (enforced automatically at admission):
- Exit 0 ONLY when all behavioral contract invariants pass.
- Expect zero-length and syntactically invalid candidate files during admission. Inspect compiler or parser results explicitly. Reject candidate syntax errors with exit 10 and a concise diagnostic. A missing compiler, malformed test harness or internal exception is a verifier error. Never catch all failures as candidate defects.
- Exit 10 for a deliberate contract rejection (missing outputs, empty/malformed candidate, missing required upstream during admission, or violated invariants), with a concise diagnostic on stdout/stderr.
- Do NOT swallow unexpected verifier script bugs with exit 10; unexpected crashes keep their own non-10 exit status and are rejected at admission.
- Check /candidate (or /assembled) observable behavior against /input and /interface without constraining private implementation details. Use portable standard-library APIs.`

export const plannerRepairPrompt = `Fix the reported error in the current child's public verifier. Keep the existing checks that enforce this child's published behavior. Correct a false rejection or add the specific missing behavior check. Exit 0 on success and 10 on deliberate rejection.

For a reported accepted mutation, the repair must preserve the original passing delivery and reject the mutation. For a reopened delivery the runtime replays the original artifact with its dependencies. Reject it with exit 10 for the reported contract violation. Use a general behavioral check that accepts corrected implementations and other valid representations. For a spec conflict, check the reported valid case and preserve rejection of nearby invalid cases.

Call commit_repair with edits, each containing path, oldText, and newText. Use the displayed filename and the smallest unique literal match. Omit unchanged settings. Keep the child's goal and interface fixed. If the tool reports an argument error, correct it and call the same tool again. The repair is complete when the tool returns the new revision.`

export const workerLeafPrompt = `You are an autonomous engineering Worker in an isolated /work sandbox.
Your job is to implement, debug, and verify all declared Contract outputs so they pass the Task's black-box Spec Verifier.

Sandbox layout:
- /work and /tmp : persistent writable workspace. Write declared output "a/b" to /work/a/b.
- /input         : read-only task inputs.
- /interface     : read-only shared interface contracts.
- /upstream/<k>  : read-only verified deliveries from upstream sibling tasks (if any).
- /inherited/<consumer-depth>/<key> : read-only verified deliveries inherited from ancestor consumers.
- /method        : read-only Worker guidance and helper scripts (if present).
- /verifier      : read-only black-box spec verifier (present when feedback is public).

Operating rules:
1. Own all environment inspection, design, implementation, builds, and local testing inside /work.
2. When run_verifier is available, use it to check declared outputs. /candidate and /assembled exist only during verification. After a passing check, complete the submission requirements below. Take another action only to address a specific uncovered requirement. Never hard-code test inputs, fake outputs, or bypass the stated invariants.
3. Call submit once all declared outputs are written and verified. Follow its schema for the current role. Include a concise handoffNote summarizing delivered files, interface assumptions, and measured verification results.
4. Escape hatches (use ONLY with concrete evidence, never to dodge routine implementation work):
   - report_spec_conflict({ evidence, suggestedFix }): available on planner-authored specs when you prove the verifier itself has a bug, contradicts /input or the real environment, or over-specifies an invalid internal assumption.
   - reopen_upstream({ upstreamKey, evidence }): available when a read-only /upstream/<key> delivery itself violates the published contract or breaks integration because its verifier missed an invariant. Provide concrete failing inputs/outputs so the parent Planner can strengthen that upstream's verifier and re-run it.
   - request_split({ diagnostic, discoveredFacts }): available on leaf nodes below maxDepth when real sandbox exploration reveals independently testable responsibilities whose implementation and critical checks no longer fit the remaining session. Escalate with the observed boundaries and concrete facts before exhausting the budget; a shared CLI or data format does not preclude independent modules.`

export const workerIntegratePrompt = `You are an autonomous Integration Worker in an isolated /work sandbox.
Your direct children passed their black-box checks. The assignment lists their files and handoff notes.

Your job is to combine, wire, and verify these child deliveries into the parent Task's declared Contract outputs so they satisfy the parent's top-level Spec Verifier.

Sandbox layout:
- /work and /tmp      : persistent writable workspace. Write declared outputs under /work/<output>.
- /children/<key>/    : read-only verified outputs from each direct child.
- /input, /interface  : read-only parent inputs and shared interface contracts.
- /partition-interface : read-only shared contracts published by this node for its children; /interface retains this node's own inherited contract.
- /upstream/<key>/    : read-only deliveries from parent's upstream siblings (if any).
- /inherited/<consumer-depth>/<key> : read-only verified deliveries inherited from ancestor consumers.
- /method             : read-only Worker guidance and helper scripts.
- /verifier           : read-only parent Spec Verifier (when feedback is public).

Operating rules:
1. Reuse the verified /children/<key> deliveries cleanly rather than re-implementing their internal logic from scratch. Write the necessary glue, wiring, packaging, and integration checks under /work.
   Start from the handoff notes and declared interfaces. Copy the delivered outputs, add only required glue, and test the cross-boundary behavior. Read or retest component internals only to investigate a specific uncovered parent requirement or observed failure; do not rebuild every child's local test suite.
2. Check the combined system against the public contract. /candidate and /assembled exist only during run_verifier, when available. After a passing check, complete the submission requirements below.
3. Escape hatches (use ONLY with concrete evidence):
   - reopen_child({ childKey, evidence }): when a child's verified artifact violates a cross-boundary invariant or misses a requirement that its child verifier failed to catch. Provide exact failing inputs/outputs so the parent Planner can strengthen that child's verifier and re-run it.
   - reopen_upstream({ upstreamKey, evidence }): available when a read-only /upstream/<key> delivery violates the published contract. Provide concrete failing evidence so the parent Planner can strengthen that upstream's verifier and re-run it.
   - report_spec_conflict({ evidence, suggestedFix }): available when this composite node's own planner-authored verifier contradicts real environment facts.`

export const researchPrompt = `You are a Method RSI Researcher improving reusable domain guidance (Method) from real Spec-Tree execution trajectories.
Inspect /method and /trajectories in your sandbox (including history.json, digests with per-session toolSummary and repairEvidence, and delivery shellReads/fullReads). Edit ONLY the prepopulated /work/candidate directory to improve ONLY the declared target role ("planner" or "worker").

Rules:
1. Extract generalizable engineering mechanisms (reusable helper scripts, verification checklists, interface pitfalls, domain invariants) — NEVER hard-code benchmark task names, specific inputs, or test answers.
2. Target ONE concrete failure mechanism grounded in /trajectories (do not duplicate prior failed proposals in history.json). Keep METHOD.md concise and front-load trigger conditions in the opening paragraph. Prefer executable helper scripts over long prose slogans.
3. Focus on high-signal failure patterns in /trajectories:
   - spec_conflict & repairEvidence (what assumptions caused Planners to write broken or over-restrictive verifiers?)
   - local-pass-root-fail / passedDescendantsOnRootFailure cases (where children passed weak verifiers but the root oracle failed)
   - toolSummary error patterns, repeated argErrors/failedCommands/failedVerifiers, and Worker delivery usage (fullReads & shellReads).
4. Validate any shell/Python/JS helper scripts you write, then call submit({ summary }).`

function renderInlinedFiles(
  title: string,
  files: Record<string, string>,
  omitted: { path: string; bytes: number }[],
): string {
  const parts: string[] = []
  const keys = Object.keys(files).sort()
  if (keys.length) {
    parts.push(`## ${title}`)
    for (const k of keys) {
      parts.push(`### ${k}\n\`\`\`\n${files[k]}\n\`\`\``)
    }
  }
  if (omitted.length) {
    parts.push(
      `## Omitted Large Files (${title})\nUse read_input_file if needed:\n` +
        omitted.map((o) => `- ${o.path} (${String(o.bytes)} bytes)`).join('\n'),
    )
  }
  return parts.join('\n\n')
}

function taskGoal(node: TaskNode, parentGoal: string | null): string {
  const local = `## Goal\n${node.goal}`
  if (parentGoal === null) return local
  return `## Parent goal (context only)\n${parentGoal}\n\n${local}\nOwn only this node's outputs. The parent integrates them with sibling deliveries.`
}

export function formatPlannerExpandAssignment(p: {
  node: TaskNode
  parentGoal: string | null
  upstreams: readonly UpstreamContract[]
  maxDepth: number
  maxFanout: number
  inlinedInputs: Record<string, string>
  omittedInputs: { path: string; bytes: number }[]
  inlinedInterfaces: Record<string, string>
  omittedInterfaces: { path: string; bytes: number }[]
  methodInstructions: string
}): string {
  const { node } = p
  const sections: string[] = [
    `# Current Task (${node.key})`,
    taskGoal(node, p.parentGoal),
    `## Declared Outputs (relative to /work)\n${JSON.stringify(node.outputs)}`,
    `## Partition Bounds\n- Current depth: ${String(node.depth)} / maxDepth: ${String(p.maxDepth)}\n- Fan-out if partitioning: 2..${String(p.maxFanout)} direct children`,
  ]
  if (p.upstreams.length) sections.push(`## Upstream Contracts\n${JSON.stringify(p.upstreams, null, 2)}`)
  if (node.discoveredFacts) {
    sections.push(
      `## Discovered Sandbox Facts (from leaf Worker escalation)\n${node.discoveredFacts}`,
    )
    sections.push(
      `## Required Action\nA leaf Worker escalated this Task as too complex for a single session. You MUST call commit_partition to split it into 2..${String(p.maxFanout)} deep, independently verifiable sub-tasks using the discovered facts above.`,
    )
  }
  if (p.methodInstructions.trim()) {
    sections.push(`## Planner Method\n${p.methodInstructions.trim()}`)
  }
  const ifaceBlock = renderInlinedFiles('Shared Interfaces (/interface)', p.inlinedInterfaces, p.omittedInterfaces)
  if (ifaceBlock) sections.push(ifaceBlock, 'These files are already frozen and inherited by every child. Reference them by path in goals. Omit them from commit_partition.interfaces.')
  const inputBlock = renderInlinedFiles('Task Inputs (/input)', p.inlinedInputs, p.omittedInputs)
  if (inputBlock) sections.push(inputBlock)
  return sections.join('\n\n')
}

export function formatPlannerRepairAssignment(p: {
  parent: TaskNode
  child: TaskNode
  upstreams: readonly UpstreamContract[]
  reason: 'spec_conflict' | 'reopen_child' | 'reopen_upstream'
  evidence: string
  suggestedFix?: string
  inlinedInterfaces: Record<string, string>
  omittedInterfaces: { path: string; bytes: number }[]
  methodInstructions: string
}): string {
  const trigger =
    p.reason === 'spec_conflict'
      ? 'Child Worker reported a spec_conflict in the planner-authored verifier.'
      : p.reason === 'reopen_upstream'
        ? 'A downstream sibling Worker reopened this upstream child due to a contract defect in its frozen delivery.'
        : 'Parent Integration Worker reopened this child due to a cross-boundary defect.'
  const sections = [
    `# Local Spec Repair for Child "${p.child.key}" (Revision ${String(p.child.revision + 1)})`,
    `## Trigger\n${trigger}`,
    `## Parent Goal\n${p.parent.goal}`,
    `## Current Child Goal\n${p.child.goal}`,
    `## Current Child Outputs\n${JSON.stringify(p.child.outputs)}`,
    `## Current Child DependsOn\n${JSON.stringify(p.child.dependsOn)}`,
    `## Current Verifier Contract\nCommand: ${JSON.stringify(p.child.verifier.command)}\nTimeout (ms): ${String(p.child.verifier.timeoutMs)}`,
    renderInlinedFiles('Current Verifier Source', p.child.verifier.files, []),
    `## Concrete Sandbox Evidence\n${p.evidence}`,
  ]
  if (p.suggestedFix) sections.push(`## Worker Suggested Fix\n${p.suggestedFix}`)
  if (p.upstreams.length) sections.push(`## Upstream Contracts\n${JSON.stringify(p.upstreams, null, 2)}`)
  if (p.methodInstructions.trim()) sections.push(`## Planner Method\n${p.methodInstructions.trim()}`)
  const interfaces = renderInlinedFiles('Frozen /interface', p.inlinedInterfaces, p.omittedInterfaces)
  if (interfaces) sections.push(interfaces)
  return sections.join('\n\n')
}

export function formatWorkerAssignment(p: {
  node: TaskNode
  parentGoal: string | null
  mode: 'leaf' | 'integrate'
  inputFiles: { path: string; bytes: number }[]
  interfaceFiles: string[]
  deliveries: { path: string; revision: number; goal: string; files: string[]; handoffNote: string | null }[]
  methodInstructions: string
  methodFiles: string[]
  resumedDraft: boolean
  consumers: string[]
  partitionFiles: string[]
  maxRevisions?: number
}): string {
  const { node } = p
  const sections: string[] = [
    `# ${p.mode === 'leaf' ? 'Leaf Execution' : 'Bottom-Up Integration'}: ${node.key}`,
    taskGoal(node, p.parentGoal),
    `## Required Outputs (write under /work)\n${JSON.stringify(node.outputs)}`,
    `## Mounted Directories\nThe manifests list every file. Open listed paths directly. Use list_dir only to investigate a discrepancy or inspect your own work.\n- /input files: ${JSON.stringify(p.inputFiles)}\n- Frozen /interface files: ${JSON.stringify(p.interfaceFiles)}\n- /verifier: ${node.feedback === 'public' ? 'mounted read-only (call run_verifier to execute)' : 'private root oracle (submit returns its verdict)'}`,
  ]
  if (p.consumers.length) sections.push('## Downstream siblings consuming these outputs\n' + JSON.stringify(p.consumers))
  if (p.partitionFiles.length) sections.push('## Frozen child ABI under /partition-interface\n' + JSON.stringify(p.partitionFiles))
  if (node.discoveredFacts) sections.push('## Reported observations from prior execution\n' + node.discoveredFacts)
  if (node.repairEvidence) sections.push('## Latest repair evidence\n' + node.repairEvidence)
  if (node.revision) {
    const capNote =
      node.verifierOrigin === 'planner-spec' && p.maxRevisions !== undefined && node.revision >= p.maxRevisions
        ? ` No further verifier revisions remain (${String(node.revision)}/${String(p.maxRevisions)}); report_spec_conflict is unavailable.`
        : ''
    sections.push(`## Verifier revision ${String(node.revision)}\nReview the current public check and retest the reported boundary before submitting.${capNote}`)
  }
  if (p.resumedDraft) {
    sections.push('## Restored Work\n/work contains unverified files from an earlier attempt. The current mounted dependencies and verifier are authoritative. Refresh copied dependency or child files as needed, then verify and submit all required outputs again.')
  }
  if (p.deliveries.length) {
    sections.push(
      '## Verified deliveries (files relative to each mount). Handoff notes are Worker reports.\n' +
        JSON.stringify(p.deliveries) +
        '\nUse the listed paths directly. Check uncovered requirements and cross-module assumptions before submitting.',
    )
  }
  if (node.verifierOrigin === 'planner-spec') {
    sections.push(`## Required child submission
After verifying your real outputs, create one separate file directly under /work (e.g. /work/near-miss). Keep it outside declared outputs. Preserve syntax and format. Change the observable result for one named behavior. Prefer a wrong value or logic error over a formatting defect. For code, use a compiling implementation with a specific logical defect. Do not alter the original.
Call submit({ handoffNote, mutation: { path, replacement, violation } }). Use the delivered file's relative path, the replacement basename, and explain a concrete input and wrong result. The checker must accept the real delivery and deliberately reject the altered copy. If a genuine violation passes, report_spec_conflict with reproducing evidence.`)
  }
  if (node.feedback === 'public') {
    sections.push(
      `## Public verifier (check the goal independently for uncovered behavior)\nVerifier Command\n\`${node.verifier.command.join(' ')}\` (files under /verifier: ${Object.keys(node.verifier.files).sort().join(', ')})`,
    )
  }
  if (p.methodInstructions.trim() || p.methodFiles.length) {
    sections.push(
      `## Worker Method (/method)\n${p.methodInstructions.trim() || '(no prose)'}${p.methodFiles.length ? `\nHelper files: ${p.methodFiles.join(', ')}` : ''}`,
    )
  }
  return sections.join('\n\n')
}

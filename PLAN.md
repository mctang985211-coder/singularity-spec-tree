# Spec-Tree RSI Platform Execution Plan

## 0. Mission & Hard Boundaries (Read First — Do Not Violate)

Spec-Tree is a **Verifier-Driven Workflow Exploration & RSI Platform**:
1. Explore autonomous workflows (direct leaf, recursive decomposition, shared interfaces, local CEGAR repair, dynamic split) starting only from public task specs, static inputs, and an externally verified private root oracle.
2. Guarantee trustworthy intermediate verification (syntax + negative probes + Worker near-miss mutation verification + repair replay) and closed-loop private root feedback without leaking private oracle details.
3. Produce uncontaminated, attributable trajectories (`sft.jsonl`, same-prefix `preferences.jsonl`, `trajectories.jsonl`, `requests.jsonl`, `card.json`) and drive cold-start Method RSI (`propose -> frozen held-out evaluate -> adopt / transfer / rollback`).

**We do NOT require Spec-Tree to beat a single Worker on token cost for easy/saturated tasks.** Collaboration overhead is expected on simple tasks; capability gain on complex multi-module tasks, trustworthy verification, high-purity training data, and verifiable Method RSI transfer are first-class goals.

### Clean Git Starting Point & Protected Worktrees
- **Active clean branch**: `feat/rsi-platform`, branched cleanly from `58d2b55` (`codex/spec-tree-step5-max`).
- **Archived prior dirty state**: `backup/codex-01a26924-20261213` (read-only reference via `git show`).
- **Protected sibling worktree**: `/home/ROXY/.codex/worktrees/spec-tree-audit/singularity-spec-tree` (contains an active live CVDP run — **NEVER edit, commit, reset, or kill processes there**; read-only inspection only).

### Non-Negotiable Engineering Rules (`AGENTS.md`)
1. **Single production path**: Zero A/B switches in `RunConfig`, zero global hidden budget switches (`experiment_budget`) in `Store`, zero fallbacks ("不兜底").
2. **File size discipline**: Target `<= 400` lines per production `src/*.ts`, hard ESLint cap `<= 500` lines. Never create an oversized file.
3. **Strict scope**:
   - Keep `src/` pure runtime (`cli.ts`, `engine.ts`, `planner.ts`, `worker.ts`, `verifier.ts`, `mutation.ts`, `replay.ts`, `sandbox.ts`, `llm.ts`, `transport.ts`, `store.ts`, `database.ts`, `checkpoint.ts`, `schema.ts`, `prompts.ts`, `inputs.ts`, `upstream.ts`, `evidence.ts`, `provenance.ts`, `contribution.ts`, `export.ts`, `rsi.ts`, `boot.ts`, `fs-op.mjs`).
   - Put experiment/corpus/RSI orchestration drivers in `scripts/` (NOT `src/`).
   - **DO NOT** build an automatic root-task generator. Root tasks come from externally verified benchmarks via `cases/README.md`.
   - **DO NOT** add Codex-specific IPC scripts (`wake.mjs`, `test-and-wake.sh`, devDependency `ws`) or host-specific Nix store hashes (`/nix/store/...`) to the repository.
   - **DO NOT** port broken legacy modules from `master@59fcc68`: `src/grader.ts` (broken weights), `src/integrity.ts` (false-positive regex audit; mutant probes already better in `src/verifier.ts`), `src/training.ts` (off-prompt DPO pairs; superseded by `scripts/corpus.mjs`), or `src/rl-bridge.ts` exporter (missing token IDs / behavior logprobs).
4. **Verification Gate after EVERY Phase**:
   ```bash
   source ./env.sh
   pnpm typecheck && pnpm lint && pnpm test
   wc -l src/*.ts | sort -n
   ```
   Every `.ts` file in `src/` MUST be `<= 500` lines (target `<= 400`). Commit each phase cleanly only after all checks pass.

---

## Phase 1: Modular Split, Unified Exit-0/10 Contract & Provenance Foundation

**Goal**: Shrink crowded core files (`store.ts`, `llm.ts`, `planner.ts`, `engine.ts`, `worker.ts`) cleanly under ~420 lines, align the verifier exit-code & schema contract, and add SHA-256 blob + root-receipt + session-start provenance.

**Read-only references**: Inspect proven patterns in `/home/ROXY/.codex/worktrees/spec-tree-audit/singularity-spec-tree/src/` (files: `database.ts`, `transport.ts`, `inputs.ts`, `evidence.ts`, `provenance.ts`, `upstream.ts`, `schema.ts`, `store.ts`, `verifier.ts`) — **never modify files in that directory, and DO NOT copy `experiment_budget` or `development_runs` global budget hacks**.

### Exact Tasks
1. **Create `src/database.ts`**:
   - Move SQLite DDL (`runs`, `nodes`, `sessions`, `requests`, `run_owners`, `session_start`, `session_mounts`, `research_sources`, `proposals`) out of `src/store.ts`.
   - Omit `experiment_budget` and `development_runs` (budgets stay strictly per-run/per-arm).
2. **Create `src/transport.ts`**:
   - Move `Transport`, `attributedFetch`, `SessionOwner`, `LlmError` out of `src/llm.ts`.
   - Keep `src/llm.ts` focused on `tool()`, `runTrackedSession()`, and `createDshRunner()`.
3. **Create `src/inputs.ts`**:
   - Move `readPlannerFileTool` (from `src/planner.ts`) and `readVerifierFiles` (from `src/cli.ts`) here.
4. **Create `src/evidence.ts` & harden `src/store.ts`**:
   - In `src/store.ts`: verify SHA-256 on `readBlob(ref)`; reject tampered/corrupt blobs loudly.
   - In `src/evidence.ts`: implement `rootEvidence(store, runId)` verifying finished private root run, root receipt binding (`candidateRef`, `verifierRef`, `origin === 'root-oracle'`, no `executionError`/`timedOut`, `exitCode` 0 iff `passed` else 10, `node.state` and `run.verdict` consistent), plus SHA-256 blob verification of inputs, verifier, and delivery manifests.
5. **Create `src/provenance.ts`**:
   - Implement `startSession`, `sessionStarts`, `researchSources` persisting `session_start(sessionId, revision, state, kind, verifierRef)` and `session_mounts(sessionId, mounts)` atomically when each session starts.
6. **Clean up `src/schema.ts`, `src/verifier.ts`, `src/upstream.ts`, `src/sandbox.ts`**:
   - Remove unused `scope`/`invariants` from `verifierSpec`/`verifierReceipt` (keep `verifierReceipt` as `z.object` for reading older receipts) and remove `interfaceNote` from `childContract`/`taskNode`/`UpstreamContract`.
   - Unify exit code contract in `src/verifier.ts` for BOTH `root-oracle` and `planner-spec`: exit `0` = pass, exit `10` = deliberate rejection, any other exit/timeout/signal/truncation = `executionError`.
   - Record `upstreamRefs` and `inheritedRefs` on `VerifierReceipt` when non-empty.
   - Move `admitChildVerifier` and `verifyDelivery` into `src/verifier.ts`.
   - In `src/upstream.ts`: add `workerMounts(store, node)` (unified manifest of mounted `/upstream`, `/inherited`, `/children` deliveries with `id, path, revision, deliveryRef, receiptRef, goal, files, handoffNote`) and `checkChildMounts(child, inherited)`.
   - In `src/sandbox.ts`: preserve `/runtime` on `PATH` when `env.PATH` is customized, and auto-bind `/nix/store` read-only ONLY if any configured `readonly` mount source starts with `/nix/store/` (clean defensive fix; no ambient host Python scanning).
7. **Remove synthetic `handoff-note.txt` & align cases**:
   - In `src/worker.ts` & `src/prompts.ts`: stop writing synthetic `handoff-note.txt` inside `/children/<key>/`; pass structured `deliveries`, `consumers`, `partitionFiles`, and `parentGoal` in Worker assignments.
   - Update built-in `cases/{smoke-sum,mini-sql-engine,multi-component-suite}/verifier/verify.py` to exit `10` on rejection (exit `0` on pass) and clean their `case.json` of removed schema fields.
   - Add concise `cases/README.md` documenting how to plug in externally verified tasks.
8. **Gate**: Run `source ./env.sh && pnpm typecheck && pnpm lint && pnpm test`. Confirm every `src/*.ts` <= 500 lines (target <= 420). Commit Phase 1 cleanly.

---

## Phase 2: Verifier Quality, Bounded Private Root Feedback & Ready-Queue Scheduler

**Goal**: Fix the 5 empirically proven runtime bottlenecks (blind verifier weak-acceptance, one-shot private root rejection, coarse wave barrier, blind `planner-repair`, and invisible tool-call budget / noisy verifier logs).

### Exact Tasks
1. **Worker-Side Near-Miss Mutation Verification (`src/mutation.ts`, `src/worker.ts`, `src/prompts.ts`)**:
   - Create `src/mutation.ts` (`mutationSpec`, `checkMutation`): for `planner-spec` nodes, `submit` requires `mutation: { path, replacement, violation }` pointing to a distinct, non-empty mutated file directly under `/work` outside declared outputs.
   - `checkMutation` substitutes the mutated blob into a copy of the candidate manifest, runs `verifyDelivery`, throws `ToolArgsError` on `executionError`, and returns `{ candidateRef, receiptRef, mutantRef, mutantReceiptRef, ..., accepted: receipt.passed }`.
   - If `mutation.accepted === true`: record `acceptedMutationRef = mutation.mutantReceiptRef` and throw `ToolArgsError` instructing Worker to call `report_spec_conflict` with concrete evidence.
2. **Dual Replay in `planner-repair` (`src/replay.ts`, `src/planner.ts`, `src/schema.ts`)**:
   - Add `pendingConflict` (`{ evidence, suggestedFix?, receiptRef?, acceptedMutationRef? }`) and `repairEvidence` to `TaskNode` (`src/schema.ts`).
   - Persist `node.pendingConflict` + `saveDraft` on `report_spec_conflict` (`src/worker.ts`) so interrupted repairs recover cleanly on `resume` (`src/engine.ts`).
   - Create `src/replay.ts` (`replayRepair`):
     - On accepted-mutation `spec_conflict`: repaired verifier MUST pass original delivery (exit 0) AND reject the reported mutation (exit 10).
     - On `reopen_child` / `reopen_upstream`: repaired verifier MUST reject the reopened delivery (exit 10).
     - On non-mutation `spec_conflict`: replay the Worker's last failing candidate and report `replayPassed` in `commit_repair` result.
   - Fix `planner-repair` blindness (`src/planner.ts`, `src/prompts.ts`): always attach `readPlannerFileTool(store, child.inputsRef, child.interfaceRef)` AND include `omittedInterfaces` in `formatPlannerRepairAssignment`.
3. **Harden Verifier Admission & Prompts (`src/verifier.ts`, `src/prompts.ts`)**:
   - Fix `stubFilePath` in `src/verifier.ts` so extensionless files vs directories don't break stub creation (handle clean relative paths safely).
   - Update `plannerVerifierPrompt` to explicitly require checking `/candidate` existence and syntax/structure BEFORE checking `/upstream/<dep>` so admission negative probes genuinely test candidate validation rather than short-circuiting on empty `/upstream`.
4. **Bounded Private Root Feedback (`src/worker.ts`, `src/engine.ts`)**:
   - In `src/worker.ts` `submit` for `node.feedback === 'private'`:
     - Persist `node.deliveryRef = candidateRef`, `node.receiptRef = null`, `node.handoffNote = args.handoffNote`, clear `workerDraftRef`, and `store.saveNode(node)` **BEFORE** running `verifyDelivery` (eliminating crash-before-oracle loss!).
     - Run `verifyDelivery` inside `submit`, persist `node.receiptRef = receiptRef`, and track `privateAttempts` (capped at `deps.config.maxRevisions + 1`, reusing existing `maxRevisions` — no new `RunConfig` field!).
     - If `!receipt.passed && !receipt.executionError && privateAttempts < maxPrivateAttempts`: do **NOT** call `exec.concludeTurn()`; return `{ submitted: false, passed: false, attemptsRemaining, feedback: 'The private root oracle rejected this candidate. Diagnose it against the public requirements and submit a corrected candidate, or report a locally reproduced child defect.' }` (ZERO private stdout/stderr/oracle leakage!).
     - Otherwise (passed, executionError, or attempts exhausted): call `exec.concludeTurn()` and return terminal status.
   - On `resume` (`src/engine.ts`, `src/checkpoint.ts`): if a private root node has `deliveryRef` without `receiptRef` (or with `executionError` receipt), verify the frozen `deliveryRef` directly without re-running Worker; if rejected on resume, demote `deliveryRef` to `workerDraftRef` and let root Worker revise cleanly.
5. **True Dependency-Ready DAG Scheduler (`src/engine.ts`)**:
   - Replace the coarse `for (const wave of waves)` loop in `executeChildren` with an event-driven ready-queue scheduler:
     - Validate acyclicity upfront via `topologicalWaves(childNodes)`.
     - Maintain `completed` (`Map<string, TaskNode>`), `inFlight` (`Map<string, Promise>`), `pending` (`Set<string>`), bounded by `this.config.concurrency`.
     - Whenever any node completes `passed`, immediately launch any `pending` child whose `dependsOn` are all in `completed` while `inFlight.size < this.config.concurrency`.
     - If any child returns `{ kind: 'reopen-upstream' }` or fails: abort sibling `AbortController`, await `Promise.allSettled`, and handle deterministically.
   - Persist `request_split` `diagnostic` together with `discoveredFacts` on `TaskNode` so it survives crash/resume.
6. **Live Tool-Call Remaining in `inspect_budget` + Bounded `run_verifier` Context (`src/llm.ts`, `src/worker.ts`)**:
   - In `src/llm.ts`: expose live `roleUsage: { toolCallsUsed, toolCallsRemaining, toolCallsLimit }` inside the `inspect_budget` tool return value (computed from the exact same `used` counter enforced by `tools.guard`).
   - In `src/worker.ts`: clip `stdout` and `stderr` returned by `run_verifier` to a bounded 8KB head+tail preview (matching `run_command`) while keeping the full 32KB in the CAS `VerifierReceipt`.
7. **Regression Tests (`test/engine.test.ts`, `test/verifier.test.ts`, `test/upstream.test.ts`, `test/budget.test.ts`)**:
   - Add tests covering: (a) mutation acceptance rejected -> `report_spec_conflict` -> dual-replay `commit_repair` passes original & rejects mutation; (b) bounded private root feedback allows in-session fix / `reopen_child` and stops cleanly at attempt cap with zero private log leak; (c) private submit crash-before-oracle resumes cleanly; (d) ready-queue DAG starts dependent child `B` immediately after fast `A` finishes while unrelated slow `C` is still running; (e) `inspect_budget` reports live `toolCallsUsed`/`toolCallsRemaining`.
8. **Gate**: Run `source ./env.sh && pnpm typecheck && pnpm lint && pnpm test`. Confirm every `src/*.ts` <= 500 lines. Commit Phase 2 cleanly.

---

## Phase 3: Pure SFT/DPO Corpus, Rich Public RSI Diagnostics & Clean `scripts/` Tooling

**Goal**: Fix the nondeterministic-prompt bug that prevented real same-prefix DPO preference pairs, give the RSI Researcher real per-session tool/error/partition observability (zero private leakage), and put all corpus/paired/RSI-cycle drivers cleanly under `scripts/`.

### Exact Tasks
1. **CRITICAL FIX — Deterministic Initial User Prompt (`src/llm.ts`, `src/checkpoint.ts`)**:
   - **Bug**: Embedding `readRunBudget()` (with millisecond `wallMs: Date.now() - runStarted`) inside the initial `user` message breaks cross-run SFT dedup AND prevents identical-prefix `preferences.jsonl` pairing.
   - **Fix**: In `runTrackedSession` (`src/llm.ts`), append ONLY deterministic static limits to the initial `user` assignment:
     ```json
     { "budget": config.budget, "roleLimits": { "toolCalls": model.toolCalls, "wallMs": model.wallMs, "outputTokens": model.outputTokens, "contextTokens": model.contextTokens } }
     ```
     Live elapsed/remaining `wallMs`, `committedTokens`, `requests`, and `toolCallsRemaining` are returned dynamically by calling `inspect_budget`!
   - Verify two runs on the same task produce 100% byte-identical initial `system` + `user` messages.
2. **Contribution & Partition Feedback (`src/contribution.ts`)**:
   - Create `src/contribution.ts`:
     - `contribution(store, nodes)`: computes per-child `matchingParentFiles`, `declaredConsumers`, mount-bound `fullReads` (via `read_file`), **PLUS** `shellReads` (detecting `run_command` args referencing `/children/<key>` or `/upstream/<key>` or `/inherited/<d>/<key>`), and `siblingOverlap`.
     - `partitionFeedback(nodes, sessions)`: computes per-composite-node `planning`, `repair`, `integration`, `subtree`, `children` costs, `childPasses`, and `parentState`.
3. **Upgrade `src/export.ts`**:
   - Use `rootEvidence`, `sessionStarts`, `complete(messages)`, `messageIdentity(messages)` (order-normalized tool IDs + canonicalized JSON args), strict `submittedDelivery` (require `deliveryRef` match), and `matchesWorkerStart` checking `revision`, `verifierRef`, `kind`, AND `session_mounts`.
   - Remove any synthetic fallback message construction when trace is empty.
   - Keep valid `planner-expand` (`commit_partition`) SFT trajectories when the root passes even if children had revisions; include `childRevisions` count on `ExportedTrajectory` so trainers can filter if desired.
   - Use objective alignment labels: `'aligned' | 'repaired-aligned' | 'local-pass-root-fail' | 'superseded' | 'failed'`.
4. **Upgrade `src/rsi.ts` & `src/cli.ts`**:
   - Enrich `buildFailureDigest` (STRICT zero private-oracle leakage):
     - Per-session `outcome`, `error`, `start`, `requests`, `committedTokens`, AND `toolSummary` (`{ totalCalls, byTool, argErrors, failedCommands, failedVerifiers, escalations }` parsed from public DSH trace!).
     - Per-node `id, parentId, dependsOn, goal, rationale, key, depth, kind, state, revision, verifierOrigin, error (redacted if private), discoveredFacts, repairEvidence, receipt (passed-only if private)`.
     - Top-level `deliveries` (`contribution`), `partitions` (`partitionFeedback`), `roleCosts`, `passedDescendantsOnRootFailure`.
   - Fix `history.json` SQL query in `proposeMethod`: require `EXISTS (SELECT 1 FROM research_sources s WHERE s.researchId = runs.id)` AND subset match on development run IDs; reject repeated `candidateRef`.
   - Support multi-development-run `rsi-propose` and multi-pair `rsi-evaluate` in `src/cli.ts`, and include `partitions` in `spec-tree inspect`.
   - Update `researchPrompt` (`src/prompts.ts`) to require concise evidence-backed single-mechanism proposals citing observed `toolSummary`, `partitions`, `deliveries`, `repairEvidence`, and `history.json`.
5. **Clean Experiment, Corpus & RSI Scripts under `scripts/`**:
   - Add `scripts/**/*.mjs` to `eslint.config.js` `disableTypeChecked` block (with Node globals) so `pnpm lint` checks scripts cleanly.
   - Create under `scripts/`:
     - `scripts/corpus.mjs`: Multi-store offline compiler emitting `trajectories.jsonl`, `requests.jsonl`, `sft.jsonl`, `preferences.jsonl` (supporting same-prefix pairs for root leaves AND child/planner roles!), and `card.json` with SHA-256 digests, family-input uniqueness, held-out isolation, and `--strip-reasoning`.
     - `scripts/paired.mjs` & `scripts/report.mjs`: Equal per-arm budget split, alternating order (`spec-tree` vs `leaf-only`), drift checks, independent root oracle replay, `report.json` + `pairs.csv` (NO hardcoded `/nix/store` special cases).
     - `scripts/rsi-cycle.mjs` & `scripts/audit-cycle.mjs`: Frozen protocol (`development` -> `rsi-propose` -> alternating `heldOut` pairs -> `decide` -> `followUp` transfer & rollback) using clean per-arm budgets (NO `store.experimentBudget`!).
     - `scripts/ablate.mjs` & `scripts/calibrate.mjs`: Offline child-delivery ablation & case oracle positive/negative calibration.
   - Update `README.md` with concise reproduction commands.
6. **Tests (`test/corpus.test.ts`, `test/paired.test.ts`, `test/engine.test.ts`)**:
   - Prove: (a) two runs on identical task produce identical initial prompt prefix and yield a real `preferences.jsonl` pair; (b) `buildFailureDigest` includes `toolSummary`, `repairEvidence`, `partitions`, `deliveries`, and leaks 0 bytes of private oracle; (c) reopened-upstream stale consumer session is marked `superseded`; (d) `rsi-cycle.mjs` & `paired.mjs` work end-to-end on frozen mock/local cases.
7. **Gate**: Run `source ./env.sh && pnpm typecheck && pnpm lint && pnpm test`. Confirm every `src/*.ts` <= 500 lines (target <= 420). Commit Phase 3 cleanly.

---

## Phase 4: Real Live Step 5 Verification & Cold-Start RSI Proof

**Goal**: Prove every new production path on a real model (`step-5` via `source ./env.sh`, preserving all traces, requests, usage, receipts under `runs/rsi-platform-live-20261213/`).

### Exact Live Runs (Stop immediately on HTTP 402/auth failure and report)
1. **Live Run 1 — Smoke & Exact-Prefix Corpus Control (`cases/smoke-sum`)**:
   - Run two arms (or `spec-tree` + `leaf-only`) with `step-5` (`effort: "xhigh"` for speed, `wallMs: 300000`) into `runs/rsi-platform-live-20261213/smoke`.
   - Audit: verify initial `user` message has NO volatile `wallMs`, `inspect_budget` returns live `toolCallsRemaining` if called, private root passes, `export-sft --eligible-only` and `scripts/corpus.mjs` succeed.
2. **Live Run 2 — Autonomous Decomposition + Mutation Check + Ablation (`cases/multi-component-suite`)**:
   - Run `cases/multi-component-suite` with `step-5` (`effort: "xhigh"`, `maxDepth: 2`, `concurrency: 3`, `budget: { requests: 120, tokens: 6000000, wallMs: 900000 }`) into `runs/rsi-platform-live-20261213/suite`.
   - Audit SQLite + traces: verify whether Planner autonomously partitioned, whether child Workers hit `mutation` verification on `submit`, whether ready-queue scheduling ran, whether root passed (or exercised bounded private root feedback / `reopen_child`), run `scripts/ablate.mjs` if composite passed, and run `export-sft` + `scripts/corpus.mjs`.
3. **Live Run 3 — Cold-Start RSI Proposal (`rsi-propose`)**:
   - Run `node src/cli.ts rsi-propose runs/rsi-platform-live-20261213/suite <runId> planner` (or `worker` depending on findings from Run 2).
   - Audit: verify Researcher read `/trajectories/digests.json` (containing `toolSummary`, `partitions`, `deliveries`) and `/trajectories/history.json`, verify 0 bytes of private oracle leaked, and inspect the submitted candidate Method.
4. **Update `PLAN.md` Evidence Ledger & Commit**:
   - Append a concise `## Live Verification Evidence (feat/rsi-platform)` section to `PLAN.md` with exact run directories, runIds, verdicts, request/token usage, paths hit vs not hit, and trace findings.
   - Run final `source ./env.sh && pnpm typecheck && pnpm lint && pnpm test`.

---

## Live Verification Evidence (`feat/rsi-platform` @ `11a1667`, 2026-12-13)

All live runs executed with real `step-5` (`effort: "xhigh"`, `provider: "singularity-local"`), **105/105 HTTP 200**, **0 unknown requests**, zero private-oracle leakage, artifacts preserved under `runs/rsi-platform-live-20261213/`:

| Run | Task & Mode | Run ID | Verdict | Reqs / Tokens / Unknown | Verified Live Paths & Findings |
| --- | --- | --- | --- | ---: | --- |
| Live Run 1a | `smoke-sum` (`spec-tree`) | `dce57b79-dd2a-4e9b-a3ad-b52e7004b2da` | **pass** | 4 / 8,427 / 0 | Autonomous `commit_leaf`; 0 volatile `wallMs` in initial `user` message; 2 eligible SFT rows. |
| Live Run 1b | `smoke-sum` (`leaf-only`) | `61f4fc61-c9a4-4466-84f1-a3eedbc484ce` | **pass** | 4 / 9,388 / 0 | Initial `worker-leaf` `user` prompt is **byte-identical** to Run 1a (`treeUser === leafUser: true`), confirming exact-prefix determinism for cross-run dedup & same-prefix DPO pairing. |
| Live Run 2 | `multi-component-suite` (`spec-tree`, unscaffolded) | `6d8c52f3-e454-4f87-b9dd-278c40e2ba84` | **pass** | 92 / 1,489,369 / 0 | Autonomous 4-child partition (`codec`, `store`, `analytics`, `pipeline` depending on all 3). **4/4 children passed Worker near-miss `mutation` checks** (`mutationChecks=4, mutationAccepted=0`); **3/4 children (`store`, `analytics`, `pipeline`) triggered live `report_spec_conflict` + `planner-repair` replay** (`rev=1`); live `inspect_budget` returned `toolCallsRemaining` (2 calls); **4/4 children passed `scripts/ablate.mjs`** (removing any child causes private root exit 10); `contribution` recorded `matchingParentFiles` (2,2,2,1), `fullReads` (3,3,3,1), and `shellReads` (4,4,4,1) with `siblingOverlap=0`. `export-sft` exported 13 eligible rows (kept root `planner-expand` with `childRevisions=3`; cleanly excluded `pipeline` `rev=1` due to an intermediate malformed JSON tool call, proving `complete(messages)` hygiene). |
| Live Run 3 | Cold-start `rsi-propose` (`planner` on Run 2) | `2dedd454-6185-410f-89d5-0308a2b05de6` | **completed** | 5 / 82,706 / 0 | Researcher read `/trajectories/history.json` + enriched `/trajectories/digests.json` (root receipt strictly `{ passed: true }`, zero private leakage) and submitted `sha256:a5ec530286c03658fbf17a809ec9b1d1f4902c950dfa668e9a46f3cce7b67ee1` targeting exact observed failure classes (no-candidate fixture/reference self-consistency preflight, single-normalized harness paths, repair payload inspection on repeated `argErrors`). |
| Corpus Export | `scripts/corpus.mjs` across Runs 1–3 | `runs/rsi-platform-live-20261213/full-corpus/card.json` | **pass** | 24 traj / 105 reqs / 16 SFT | Deduplicated multi-run `sft.jsonl`, `trajectories.jsonl`, `requests.jsonl`, SHA-256 `card.json` verified. (`preferences.jsonl` = 0 because all 3 judged live runs passed; multi-role same-prefix preference pairing verified in unit regression `test/corpus.test.ts`.) |

**Paths verified by regression tests (`39/39`) not yet triggered by natural failures in Live Runs 1–3** (remain open for hard-task live coverage in Milestone A):
- `mutationAccepted > 0` -> dual-replay `commit_repair` (all 4 live child verifiers rejected their Worker's near-miss mutation on first check; covered by `engine.test.ts #13`).
- `rootRejects > 0` -> bounded in-session private root feedback & recovery (Run 2 passed private root on first submission; covered by `engine.test.ts #14–15`).
- End-to-end held-out + follow-up transfer adoption via `scripts/rsi-cycle.mjs` (covered by `paired.test.ts`; live multi-family Gate 3 run is Milestone B).

## Roadmap Beyond Phase 4 (Next Milestones)
- **Milestone A (Hard-Task Capability Frontier)**: Run paired + ablation trials on externally verified hard tasks (e.g., `CVDP` hardware tasks, `Goban` persistent vector search, multi-module compiler/persistence benchmarks) measuring capability frontier (`pass` rate delta, mutation catch rate, root-feedback recovery rate) rather than easy-task token savings.
- **Milestone B (Gate 3 Multi-Round RSI Transfer)**: Run `scripts/rsi-cycle.mjs` across 4+ distinct non-trivial task families (`development`, 2 `heldOut` with reverse pairs, 1 `followUp`) to close a real cold-start Method adoption & transfer cycle.
- **Milestone C (Gate 4 SFT/DPO & Online RL)**: Train/evaluate on exported `sft.jsonl` + same-prefix `preferences.jsonl`; add `ResourcePool` (`verifierConcurrency`) + HTTP `409`/snapshot-header verification (`x-policy-snapshot-id`) + real token-ID/behavior-logprob rollout export once external RL gateway & CosyVoice oracle prerequisites are ready.

## Milestone A–C Execution Ledger (`feat/rsi-platform`, 2026-12-13)

### Milestone A: Hard-Task Paired Frontier (`runs/milestone-a-20261213/`) & Un-triggered Fault Paths
- **Calibration**: Verified `scripts/calibrate.mjs` (`pass=` exit `0`, `fail=` exit `10` with `SINGULARITY_PYTHON=/home/ROXY/.local/bin/python3`) across `async-fifo`, `cvdp-rvx-0002`, `buckyball-goban-int8`, `certified-search`, `mini-sql-engine`, `multi-component-suite`, `ledger-pipeline`, `transit-journey-suite`, and `inventory-valuation` (`9/9`).
- **Multi-module software (`paired-software`)**:
  - `certified-search` R1: `spec-tree` (`c3721cbd`) **pass** (`99` reqs, `1,991,485` committed tokens, `-53.7%` vs `leaf-only` `bdc3cc08` `pass` `110` reqs / `4,296,645` committed tokens), triggering `mutationChecks=3, mutationRejected=3, specConflicts=2, rootRejects=1, rootRecoveries=1`. R2: `leaf-only` (`497e07e5`) hit `budget` (`4,447,086`), `spec-tree` (`55f5ae8a`) errored (`3,659,792`, worker ended without calling `submit` at `rev=2` on RUP checker issue).
  - `mini-sql-engine` R1: `leaf-only` (`6b7dc25e`) **pass** (`35` reqs, `994,760` tokens); `spec-tree` (`22ae786e`) hit `budget` (`89` reqs, `2,232,294` tokens, `mutChecks=2, specConflicts=3`).
- **CVDP hardware**:
  - `paired-cvdp-fifo` (`async-fifo`): `leaf-only` **2/2 pass** (`303edf15`: `2,502,279`; `6b51b05e`: `1,876,640`); `spec-tree` **0/2** (`b8ca7343` `budget` `5,029,425`, `mutChecks=5, specConflicts=1`; `c2f33ac7` `execution-error` `2,182,812`, worker stopped without `submit` at `rev=2` on `$fscanf` EOF verifier bug).
  - `paired-cvdp-rvx-v3` (`cvdp-rvx-0002`, `500` reqs / `20M` tokens / `3600s` / `maxRevisions=3`) + standalone `leaf-only`: `spec-tree` (`be521dea`) passed all 7 leaf modules (`core:r3, bus:r0, ram:r1, uart:r3, gpio:r0, machine-timer:r1, spi:r2`) with `mutChecks=8, specConflicts=10, reopenChild=1` and hit `20M` token budget in `compute-fabric:r1` (`476` reqs, `19,927,919` tokens); `leaf-only` `48b74685` stopped at req 4 (`84,848` tokens) on `Provider finish_reason: content_filter`. Standalone `leaf-only` runs `rvx-leaf-v3` (`bcae4061`: **pass**, `77` reqs, `4,595,580`) and `rvx-leaf-v3-2` (`b0a3a65c`: **pass**, `142` reqs, `11,348,365`) passed.
- **Goban INT8 search (`buckyball-goban-int8`)**:
  - `paired-goban` (`2400s` / `1200s` worker): `spec-tree` (`58922c75`) hit `budget` (`8,563,895` tokens, `mutChecks=3, specConflicts=3`); `leaf-only` (`531b1ab7`) **fail** (`79` reqs, `5,461,106` tokens, `rootRejects=2, rootRecoveries=0`). Retry `goban-leaf-2` (`9d7cf7c1`) hit `1200s` worker wall-time (`9,984,503` tokens).
  - `paired-goban-v2` (`3600s` / `2400s` worker / `maxRevisions=3`): R1 `spec-tree` (`e84d700e`) **pass** across depth 0/1/2 (`224` reqs, `9,853,422` tokens, `mutChecks=4, specConflicts=5`); R1 `leaf-only` (`9736f2dc`) halted mid-run per user quota stop.
- **Controlled `mutationAccepted -> dual-replay` live test (`runs/milestone-a-20261213/controlled-dual-replay`, labeled controlled)**: `b55ade12` **pass** (`31` reqs, `134,059` tokens), triggering `mutationChecks=3, mutationAccepted=1, dualReplayRepairs=1, specConflicts=1, rootRejects=1, rootRecoveries=1`. Root-caused and fixed DSH `Error: invalid arguments: ` prefix masking `Spec Verifier failed` / `Verifier accepted the mutation` via shared `unwrapToolError` in `src/export.ts`, `src/rsi.ts`, and `scripts/report.mjs` (+ `test/corpus.test.ts` regression).

### Milestone B: Cold-Start RSI Cycles (`runs/milestone-b-20261213/`)
- `cycle-v2`: Completed full `development -> rsi-propose -> 2 alternating heldOut -> decision -> audit-cycle.mjs` (`exit 0`, `467` reqs, `7,877,987` committed tokens). Candidate Method (`sha256:256acdbc...`) passed both held-out families with token/revision gains (`suite`: `1,469,617` vs `1,542,993`; `transit`: `1,285,470` known / `1,364,146` committed, `0` rev vs `1,894,132`, `4` rev), yet `decision.json` remained `status: "rejected"` (`activeRef` unchanged) because 1 upstream HTTP `503` in `candidate-1` (`ccf57ee8`) triggered the fail-closed `unknownRequests > 0` gate (`"Token use is unknown for one or more requests"`).
- `cycle-v3`: Audited (`exit 0`, `status: "rejected"`, `516` reqs, `9,154,703` committed tokens); `candidate-0` saved tokens (`1,533,338` vs `2,480,965`), while `candidate-1` used more tokens (`2,076,873` vs `1,598,715`) plus `503` `unknownRequests`.
- Note: `cycle-v4` (`c445233f`) hit worker tool-call budget in `development`; `cycle-v5` was stopped at req 4 (`4,738` tokens) to conserve remaining API quota. Neither `cycle-v2` nor `cycle-v3` entered `followUp` promotion transfer because fail-closed rejection fired cleanly prior to adoption.
- **`09fc54a` conservative-bound re-evaluation & `cycle-v2-transfer` follow-up (`runs/milestone-b-20261213/cycle-v2-transfer/`)**:
  - Under `09fc54a`'s mathematically sound upper/lower bound (`candidate.committedTokens < 0.9 * baseline.knownTokens`), frozen `cycle-v2` re-evaluates to `promote: true` (`3,437,125 -> 2,833,763` conservative tokens `-17.6%`, `6 -> 2` revisions).
  - Executed the paired `followUp` transfer trial on `inventory-valuation` on `09fc54a` (`step-5 xhigh`, `baseMethodRef=sha256:cbc07836...` vs `activeMethodRef=sha256:256acdbc...` projected into `7/7` Planner sessions):
    - `next-baseline` (`92bd5747`): **pass**, `49` reqs, `584,157` known / `663,370` committed (`1` HTTP 503), `0` revisions, `512.4s`, `3/3` mutation rejected, `10/11` eligible SFT.
    - `next-active` (`fe944eac`): **pass**, `43` reqs (`-12.2%`), `566,838` known/committed (`0` unknown), `0` revisions, `476.3s` (`-7.0%`), `3/3` mutation rejected, `3/3` ablation rejected, `11/11` (100%) eligible SFT (`worker-leaf` `-23.6%`, `worker-integrate` `-46.2%`).
  - **Live proof of `09fc54a` `preflight_fixtures`**: Both arms wrote startup fixture preflight checks (`3/3` children each). In `fe944eac`, `sanityCheckVerifier` caught a real manual big-integer expectation mismatch on `empty-candidate` (`exit 1`) at `commit_verifier` and fixed it in 1 turn before any Worker launched — eliminating all `spec_conflict`s across all 6 children (`0` revisions total) and cutting total run cost to ~`570K` tokens.
  - **Official `transfer.json` verdict**: `promote: false` (`rolled-back`, `activeRef` stays `baseMethodRef`) because `566,838` is `-3.0%` vs `baseline.knownTokens` (`584,157`, `< 10%` threshold; `-14.6%` vs `committedTokens` `663,370`) and both arms saturated at `0` revisions — directly because `09fc54a` already folded `sha256:256acdbc`'s core fixture-preflight mechanism into the baseline `plannerVerifierPrompt`. Future RSI rounds on `09fc54a` now start from this stronger 0-revision baseline and should target new unresolved failure modes (e.g. Worker implementation/integration or hard RTL/BEMU tasks).

### Milestone C: Corpus Export & Blocked Training/RL Gates (`runs/milestone-c-20261213/corpus`)
- Exported via `scripts/corpus.mjs` with `heldOut: ["suite", "transit", "algebra"]` (`14` held-out entries excluded, zero held-out contamination): `300` `trajectories.jsonl`, `3,318` `requests.jsonl`, `68` `sft.jsonl` (`ledger: 41, certified-search: 11, buckyball-goban-int8: 11, smoke-sum: 3, mini-sql-engine: 1, async-fifo: 1`), and `0` `preferences.jsonl` pairs (`531b1ab7` was the sole `verdict: 'fail'` run on `feat/rsi-platform` and lacked a matching-prefix `pass` peer when API runs stopped).
- **Blocked locally**: only `1x Tesla T4` (`15360 MiB`), `/home/ROXY/.local/bin/python3` has no `torch`/`transformers`/`trl`/`peft`/`datasets`/`accelerate`/`vllm`, and `SINGULARITY_PLANNER_RL_BASE_URL` / CosyVoice oracle are unset; offline SFT/DPO fine-tuning and Gate 4 online RL (`ResourcePool`, `x-policy-snapshot-id` HTTP `409`) remain blocked pending GPU training environment and external RL/CosyVoice endpoints.

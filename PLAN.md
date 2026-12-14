# Singularity Spec-Tree Roadmap

> Single authoritative execution plan for `feat/rsi-platform`. Historical experiment ledgers and run evidence live under `runs/`.

## Mission

Spec-Tree is a **Verifier-Driven Workflow Exploration, RL Trajectory & RSI Platform**:
1. **Autonomous Workflow Exploration**: Discover direct leaf, recursive decomposition, frozen shared interfaces, local CEGAR repair, and dynamic split starting solely from public task specs, static inputs, and an independent private root oracle.
2. **Trustworthy Verification**: Keep child `planner-spec` verifiers strictly binary (`exit 0` pass / `exit 10` deliberate rejection, distinct execution errors), allow safe ephemeral verifier self-testing without bypassing Workers, enforce Worker near-miss mutation checks and dual-replay repair, and support Harbor scalar `reward` / `metrics` on root oracles without private leakage.
3. **RL & Dual-Loop RSI Ready**: Produce clean, single-source-of-truth trajectories (ATIF v1.7, SFT, same-prefix preferences, and hierarchical credit-assignment signals) that feed both weight-level RL/SFT/DPO (e.g., Harbor / Bloom / veRL / SkyRL) and lightweight outer-loop Method evolution.

## Hard Engineering Rules (`AGENTS.md`)

- **One production path per mechanism**: Zero A/B switches in `RunConfig`, zero hardcoded historical run hashes or task-specific hooks in `src/`.
- **File size discipline**: Target `<= 400` lines per production file in `src/` and `scripts/`, hard ESLint limit `<= 500` lines.
- **Verification gate**: `source ./env.sh && pnpm typecheck && pnpm lint && pnpm test`, Harbor Python unit tests, `git diff --check`, plus targeted live verification on changed paths before committing.
- **Sibling worktrees**: Preserve active worktrees with pending edits (per `AGENTS.md`).

---

## Stage 0: Clean Core Rebuild (Gate 1 Closure)

**Goal**: Eliminate accumulated glue, dual-parsing, and audit-driven bloat on `feat/rsi-platform` so every mechanism has one authoritative, minimal, crystal-clear implementation.

- [x] **Delete glue & non-generic runtime hacks**:
  - Remove `SIMPLIFICATION_PLAN.md`, `src/verifier-preflight.py` (restore pure syntax checks: `py_compile`, `bash -n`, `node --check`), `src/verification-scopes.json` (keep `hasPrivateOracle` pure; handle legacy exclusions in corpus manifests), and untracked `__pycache__/*.pyc`.
- [x] **Structured domain outcomes on `submit`**:
  - Reserve `ToolArgsError` strictly for invalid tool arguments. Return discriminated JSON from public `submit` (`submitted`, `verifier-rejected`, `verifier-error`, `mutation-accepted`, `mutation-error`), fixing mutation attribution across Worker, ATIF, reports, and digests with zero extra DB tables.
- [x] **Safe sandboxed `test_verifier` for `planner-verifier`**:
  - Expose an ephemeral `test_verifier` tool running the real verifier sandbox against tiny discarded witness/probe files (never persisted or mounted to Workers — zero bypass risk), eliminating blind verifier authoring defects.
- [x] **Selective dependency-closure abort in `SpecTreeEngine`**:
  - Replace the single shared sibling `AbortController` in `executeChildren` with per-child controllers so `reopen-upstream` aborts only the affected dependency closure and preserves unrelated parallel siblings' verified deliveries.
- [x] **Read-only `Store` & canonical single-pass trace parser (`src/trace.ts`)**:
  - Add `Store.openReadOnly(root)` (zero directory creation, zero WAL/DDL/migration writes) and remove all `Object.create(Store.prototype)` workarounds across `scripts/` and `adapters/harbor/`.
  - Parse each DSH JSONL trace once in `src/trace.ts` and reuse across `export.ts`, `contribution.ts`, `digest.ts`, `report.mjs`, `corpus.mjs`, and `scripts/atif/`.
  - Record causal `parentSessionId` in `session_start` and slim `scripts/atif/` from ~1,540 lines to a thin ATIF v1.7 assembler validated by Harbor's SDK.
- [x] **Harbor `exec_bridge.py` concurrency & security hardening**:
  - Acquire the container lock only when `bind_root_links=True`; run isolated per-exec workspaces concurrently when `bind_root_links=False`; block container-to-host symlink escapes, preserve pre-existing container symlinks, and drain cancellations cleanly.
- [x] **Clean commit sequence & live smoke verification**:
  - Offline verification green (`pnpm typecheck`, `pnpm lint`, `82/82` Node tests, `10/10` Harbor Python tests, `git diff --check`).
  - Live `step-5 xhigh` verification (`runs/stage0-rebuild-live-20261214/`, `90/90` HTTP 200, Harbor 0.28.0 SDK ATIF validation pass, `0` unlinked subagents, `0` private oracle leaks):
    - `harbor-task-stats` (`4ac625a2`): **pass** (`reward: 1`, `4/4` checks, `6` reqs / `15,792` tokens, `0` unknown, `2/2` SFT, exact single-token ATIF conservation).
    - `multi-component-suite` (`5bf59ac6`, unscaffolded + live `resume` after `analytics` verifier 300s timeout preserving `codec`/`store` admitted draft): **pass** (`84` reqs / `1,139,511` known / `1,192,457` committed tokens, `1` unknown, `13` live `test_verifier` calls catching harness bugs pre-commit, `3/3` structured `submit` near-miss mutations rejected, `2` `spec_conflict` → `planner-repair` cycles, `15/15` non-root sessions with `parentSessionId`, `3/3` ablation rejected, `9` eligible SFT).
    - Trace finding for Stage 1 polish: flattening `test_verifier` args to top-level `verifierSpec.extend({ candidateFiles })` avoids occasional model `timeoutMs` nesting errors.

---

## Stage 1: Hard-Task Tree Capability (Gate 2)

**Goal**: Demonstrate reproducible net capability or quality-adjusted gains on unscaffolded mid-size and hard multi-module tasks (including real Harbor containerized tasks).

- [ ] **Real container verification**: Run `SpecTreeHarborAgent` + `HarborExecBridge` against real Podman/Docker Harbor tasks (replacing `FakeEnvironment`-only smoke evidence).
- [ ] **Fix remaining runtime cliffs**: Replace hard `maxRevisions` Worker termination cliffs with explicit escalation/fallback semantics; reduce integration Worker copy overhead.
- [ ] **True cost & quality accounting**: Report independent root pass rate, Harbor scalar `reward`, `outputTokens`, and wall-clock time alongside `knownTokens`/`committedTokens` (eliminating cached-read distortion).
- [ ] **Frozen multi-seed paired evaluation**: Run alternating `spec-tree` vs `leaf-only` pairs across 2–3 independent, unscaffolded multi-module benchmarks + child ablation checks to close Gate 2.

---

## Stage 2: Next-Gen RL & Dual-Loop RSI Platform (Gates 3–4)

**Goal**: Make Spec-Tree a first-class trajectory generator and self-improving harness for weight-level RL/SFT/DPO (Bloom / Harbor / veRL / SkyRL) and fast outer-loop Method evolution.

- [ ] **Native RL rollout wire contract**:
  - Capture `prompt_token_ids`, `completion_token_ids`, behavior `logprobs`, sampling params (`seed`, `temperature`, `top_p`), compaction boundaries, and `x-policy-snapshot-id` + HTTP `409` stale-policy handling in `src/transport.ts` and `src/database.ts`.
  - Populate ATIF v1.7 native RL token-ID / logprob fields directly from recorded request responses.
- [ ] **Hierarchical credit-assignment export**:
  - Preserve scalar root `reward`/`metrics`, child verifier outcomes, mutation catch/miss, repair replay deltas, ablation necessity, and per-step tool-validity `loss_mask` in `export.ts` and ATIF so offline/online RL trainers do not supervise invalid tool calls.
- [ ] **High-throughput rollout runtime**:
  - Add a decoupled `ResourcePool` separating LLM concurrency from sandbox/verifier concurrency, remove global `process.env.DSH_HOME` serialization, and add $G$-sample group rollout support for GRPO / RLOO / same-prefix DPO.
- [ ] **Dual-loop RSI closure**:
  - Pair fast multi-seed statistical Method evolution (outer loop) with Bloom/Harbor weight-level SFT/DPO/GRPO (inner loop), closing Gate 3 held-out + transfer promotion and Gate 4 full-chip / online RL prerequisites.

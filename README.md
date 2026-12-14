# Singularity Spec-Tree

[![CI](https://github.com/mctang985211-coder/singularity-spec-tree/actions/workflows/ci.yml/badge.svg)](https://github.com/mctang985211-coder/singularity-spec-tree/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Verifier-Driven Hierarchical Software Engineering, Harbor ATIF v1.7 Trajectory Engine, and Cold-Start Method RSI Platform (`v0.1.0-alpha` Research Preview).**

Spec-Tree explores autonomous hierarchical workflows starting only from a public task specification, static inputs, and an independent private root oracle. Instead of relying on hand-authored pipelines or unchecked agent delegation, every decomposition boundary is governed by frozen shared interfaces, planner-authored black-box verifiers, worker near-miss mutation checks, local CEGAR replay repair, and content-addressed provenance.

## Architecture

```mermaid
flowchart LR
  Task["Public Spec + Static Inputs"] --> Planner["Planner (expand / verifier / repair)"]
  Planner -->|commit_leaf| Leaf["Worker (bwrap / Harbor ExecBridge)"]
  Planner -->|commit_partition| Author["Verifier Authors (test_verifier + commit_verifier)"]
  Author -->|frozen interfaces + binary 0/10 checkers| DAG["Dependency-Ready Child Workers"]
  DAG -->|structured submit + near-miss mutation| Repair["Local CEGAR Repair (dual-replay)"]
  Repair -->|selective dependency-closure reopen| DAG
  DAG -->|verified deliveries| Integrate["Integration Worker"]
  Leaf --> Oracle["Independent Private Root Oracle (exit 0/10 or Harbor reward.json)"]
  Integrate --> Oracle
  Oracle --> Store["SQLite + SHA-256 CAS (Store.openReadOnly)"]
  Store --> Trace["Single-Pass Trace Parser (src/trace.ts)"]
  Trace --> SFT["SFT & Same-Prefix DPO Corpus"]
  Trace --> ATIF["Harbor ATIF v1.7 Trajectory"]
  Trace --> RSI["Pareto Method RSI (propose -> held-out -> transfer)"]
```

### Key Design Properties

- **Trustworthy Child Verification (`src/planner.ts`, `src/verifier.ts`, `src/mutation.ts`, `src/replay.ts`)**:
  - `planner-verifier` includes an ephemeral `test_verifier` tool (same top-level `command`/`files`/`timeoutMs` schema as `commit_verifier` + `candidateFiles`) to dry-run harnesses against tiny discarded witnesses before committing — zero bypass risk and zero leakage into `/verifier`.
  - Admission runs pure syntax checks (`py_compile`, `bash -n`, `node --check`) and probes empty/zero-byte/corrupt stubs to reject rubber-stamp verifiers (`exit 0` pass / `exit 10` deliberate rejection; crashes/timeouts stay distinct `executionError`).
  - Child `submit` returns structured JSON (`submitted`, `verifier-rejected`, `verifier-error`, `mutation-accepted`, `mutation-error`), verifies a compiling near-miss mutation, and drives dual-replay `commit_repair` (preserving valid delivery while rejecting the missed mutant).
- **Isolated Execution & Selective Recovery (`src/engine.ts`, `src/worker.ts`, `src/sandbox.ts`, `src/sandbox-exec.ts`)**:
  - Workers execute in Linux bubblewrap (`bwrap`) sandboxes or external containers via `SandboxBackend` (`--exec-bridge` / `HarborExecBridge`).
  - Ready-queue DAG scheduling starts dependent children immediately; `reopen-upstream` aborts and invalidates only the affected dependency closure while preserving unrelated parallel siblings' deliveries.
  - Private root-oracle feedback is bounded to `maxRevisions + 1` judgments across resumes with zero private log leakage.
- **Single-Pass Provenance & Harbor Ecosystem (`src/store.ts`, `src/trace.ts`, `scripts/atif/`, `adapters/harbor/`)**:
  - Every session, request, DSH trace, CAS blob, delivery, and receipt is persisted in SQLite (`spec-tree.sqlite`) + SHA-256 CAS (`objects/`), with causal `parentSessionId` tracking.
  - Offline inspection, SFT/DPO export, ablation, audit, and ATIF v1.7 export open stores via `Store.openReadOnly` and decode each trace once in `src/trace.ts`.

## Status (`v0.1.0-alpha`)

- **Verified offline**: `pnpm typecheck`, `pnpm lint`, `82/82` Node unit/integration tests, `10/10` Harbor Python adapter tests.
- **Verified live (`step-5 xhigh`, Harbor 0.28.0 SDK ATIF validation)**: end-to-end Harbor `reward.json` import/run (`4/4` checks, `reward=1`), unscaffolded autonomous decomposition + live `resume` + `test_verifier` + structured `submit` mutation rejection + `spec_conflict` repair + `3/3` independent child ablation + single-token ATIF conservation with `0` unlinked subagents and `0` private oracle leaks.
- **What is still in progress** (see [PLAN.md](PLAN.md)): Stage 1 real Docker/Podman Harbor container runs & multi-seed Gate 2 paired frontier studies; Stage 2 native RL rollout capture (`prompt_token_ids`, `completion_token_ids`, behavior `logprobs`, HTTP `409` `x-policy-snapshot-id`, decoupled `ResourcePool`, and $G$-sample group rollouts).

## Quickstart

### Prerequisites

Linux with Node 24 (`source ./env.sh`), pnpm 11, Python 3 (`/usr/bin/python3`), and unprivileged user-namespace bubblewrap (`/usr/bin/bwrap`).

```bash
source ./env.sh
pnpm install --frozen-lockfile
pnpm typecheck
pnpm lint
pnpm test
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s adapters/harbor/tests -v
```

### Bring Your Own OpenAI-Compatible Model

1. Copy [.env.example](.env.example) to `.env` and set your Chat Completions endpoint (must support streaming usage and function tool calls):

```bash
cp .env.example .env
# Edit .env:
#   SINGULARITY_SPIKE_BASE_URL=https://your-gateway.example/v1
#   SINGULARITY_SPIKE_API_KEY=your-api-key
source ./env.sh
```

2. Register your model ID under `providers.singularity-local.models` in [cordis.patch.yml](cordis.patch.yml) (built-in aliases include `step-5`, `deepseek-v4.1-flash`, and `deepseek-v4.1-flash-1017`), and set `config.models.{planner,worker}.model` + `effort` in your target `case.json` (built-in offline tasks under [cases/](cases/README.md) default to `deepseek-v4.1-flash-1017`; `scripts/import-harbor.mjs` accepts `--model` and `--effort`).

## Running and Inspecting

```bash
# Single Spec-Tree run vs single-Worker baseline (--mode leaf-only; optional --exec-bridge <url>)
node src/cli.ts run cases/mini-sql-engine/case.json --out runs/sql-tree
node src/cli.ts run cases/mini-sql-engine/case.json --mode leaf-only --out runs/sql-leaf

# Inspect run tree, root reward/metrics, partition usage, and cost breakdown (read-only)
node src/cli.ts inspect runs/sql-tree <run-id>

# Export attributed SFT JSONL, Harbor ATIF v1.7 trajectory JSON, or resume an interrupted run
node src/cli.ts export-sft runs/sql-tree <run-id> --eligible-only
node scripts/export-atif.mjs runs/sql-tree <run-id> --out runs/sql-tree/trajectory.json
node src/cli.ts resume runs/sql-tree <run-id>
```

## Harbor Integration

```bash
# Import a Harbor task (Python 3.11+ tomllib for task.toml; local verifier for tests/test.sh)
node scripts/import-harbor.mjs <harbor-task-dir> <out-case-dir> --model step-5 --effort xhigh

# Run Harbor adapter unit tests (SpecTreeHarborAgent + HarborExecBridge under adapters/harbor/)
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s adapters/harbor/tests -v
```

- Root-oracle verifiers mount writable `/logs/verifier` and parse Harbor `reward.json` / `reward.txt` into `VerifierReceipt.reward` and `VerifierReceipt.metrics` (priority: numeric `reward` field → `reward.txt` → single numeric JSON metric; ambiguous/malformed files are execution errors). Child `planner-spec` verifiers remain strictly binary exit `0`/`10`.
- `SpecTreeHarborAgent` executes inside a Harbor container via `HarborExecBridge` (`--exec-bridge` / `SINGULARITY_SANDBOX_EXEC_URL`), runs a public delivery-only pre-upload check (`verification_scope=delivery-only`, excluded from private-root SFT/RSI authority), exports ATIF v1.7 validated against Harbor's `Trajectory` model, and leaves authoritative scoring to Harbor's evaluator.
- Private-root scoring and corpus exports require `feedback === 'private'` and `verifierOrigin === 'root-oracle'` (`hasPrivateOracle`). To exclude historical non-authoritative verifier digests when exporting legacy stores, pass `excludedVerifiers` in the `scripts/corpus.mjs` manifest.

## Paired Evaluation and Corpus Export

```bash
# Calibration check on positive and negative controls (single-task protocol)
node scripts/calibrate.mjs <single-task-protocol.json> runs/calibration pass=<golden-dir> fail=<bad-dir>

# Freeze and execute paired spec-tree vs leaf-only trials, then audit/report
node scripts/paired.mjs cases/paired.json runs/paired-study
node scripts/report.mjs runs/paired-study

# Export offline training corpora (trajectories, requests, SFT, same-prefix DPO preferences)
node scripts/corpus.mjs runs/paired-study/corpus-input.json runs/paired-study/dataset

# Ablate child deliveries against a passing composite root oracle
node scripts/ablate.mjs runs/paired-study <composite-pass-run-id> runs/ablation-check
```

## Method RSI Cycle

```bash
# Single-run proposal (optional Pareto --frontier <frontier.json>) & paired held-out evaluation
node src/cli.ts rsi-propose runs/dev <dev-run-id> worker [more-dev-runs...] [--frontier <frontier.json>]
node src/cli.ts rsi-evaluate <base-store> <base-run> <cand-store> <cand-run> [...]

# Frozen cold-start RSI cycle (single-task or multi-task GEPA Pareto frontier) & independent audit
node scripts/rsi-cycle.mjs <protocol.json> runs/rsi-cycle
node scripts/audit-cycle.mjs runs/rsi-cycle
```

- Promotion requires at least one passing candidate, retention of previously accepted cases and their scalar rewards, plus either higher pass count, `< 0.9 * baseline.knownTokens` conservative committed tokens, or halving revisions (from `>= 2`) at non-increasing conservative tokens, followed by a separate transfer pair.
- Every dataset export excludes held-out families, verifies `rootEvidence` and CAS hashes, redacts private-oracle details from failure digests, separates `malformed-tool-args` from `incomplete` traces via `traceValidity()`, excludes `superseded` sessions and ambiguous continuations, and emits same-prefix `preferences.jsonl` across root leaves, child workers, and planner roles.

## Roadmap & License

- Development roadmap: [PLAN.md](PLAN.md)
- Engineering rules: [AGENTS.md](AGENTS.md)
- License: [MIT](LICENSE)

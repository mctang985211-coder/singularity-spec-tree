# Spec-Tree

Spec-Tree evaluates autonomous hierarchical software engineering against independent black-box contracts. A Planner inspects public inputs and decides whether to commit a leaf directly (`commit_leaf`) or partition (`commit_partition`) into dependency-ordered child tasks with frozen interfaces and planner-authored verifiers (`commit_verifier`). `planner-verifier` sessions include an ephemeral `test_verifier` tool to dry-run candidate verifiers against toy or invalid fixtures in a fresh sandbox before committing. Admission runs pure syntax checks (`py_compile`, `bash -n`, `node --check`) and probes invalid stubs to reject rubber-stamp verifiers; a correct delivery must still pass during execution. `commit_repair` enforces replay checks and rejects no-op repairs with identical failure output. Workers run in isolated Linux bubblewrap sandboxes, receive structured JSON outcomes from `submit` (`submitted`, `verifier-rejected`, `verifier-error`, `mutation-accepted`, `mutation-error`, `private-rejected`), verify near-miss mutations on child tasks, escalate local spec flaws or upstream defects (`report_spec_conflict`, `reopen_child`, `reopen_upstream`, `request_split`) while within `maxRevisions` (with cap exhaustion disclosed), integrate child deliverables, and receive private root-oracle feedback limited to `maxRevisions + 1` judgments across resumes without leaking oracle logs.

Every session, LLM request, tool trace, CAS blob, delivery, and verification receipt is persisted in SQLite (`spec-tree.sqlite`) + content-addressed objects (`objects/`). Offline inspection, corpus export, ATIF v1.7 export, and audit tools open stores via `Store.openReadOnly` and share single-pass trace parsing in `src/trace.ts` (feeding `export-sft`, `scripts/report.mjs`, `scripts/corpus.mjs`, and the slim ATIF v1.7 exporter under `scripts/atif/`).

## Environment

Linux with Node 24 (`source ./env.sh`), pnpm 11, Python 3 (`/usr/bin/python3`), and unprivileged user-namespace bubblewrap (`/usr/bin/bwrap`).

```bash
source ./env.sh
pnpm install --frozen-lockfile
pnpm typecheck
pnpm lint
pnpm test
```

For live runs against a Chat Completions endpoint supporting streaming usage and tool calls, configure `.env` from [.env.example](.env.example) (or pass `SINGULARITY_ENV_FILE`) before running `source ./env.sh`, or export directly:

```bash
export SINGULARITY_SPIKE_BASE_URL=https://example.org/v1
read -rs SINGULARITY_SPIKE_API_KEY
export SINGULARITY_SPIKE_API_KEY
# Optional overrides: SINGULARITY_NODE_BIN, SINGULARITY_PYTHON, SINGULARITY_BWRAP,
# and SINGULARITY_PLANNER_RL_BASE_URL / SINGULARITY_PLANNER_RL_API_KEY for the RL route.
```

Model aliases and compaction policies are registered in [cordis.patch.yml](cordis.patch.yml). Built-in offline benchmarks live under [cases/](cases/README.md).

## Running and Inspecting

```bash
# Single Spec-Tree run vs single-Worker baseline (--mode leaf-only; optional --exec-bridge <url>)
node src/cli.ts run cases/mini-sql-engine/case.json --out runs/sql-tree
node src/cli.ts run cases/mini-sql-engine/case.json --mode leaf-only --out runs/sql-leaf

# Inspect run tree, root reward/metrics, partition usage, and cost breakdown
node src/cli.ts inspect runs/sql-tree <run-id>

# Export attributed SFT JSONL, Harbor ATIF v1.7 trajectory JSON, or resume an interrupted run
node src/cli.ts export-sft runs/sql-tree <run-id> --eligible-only
node scripts/export-atif.mjs runs/sql-tree <run-id> --out runs/sql-tree/trajectory.json
node src/cli.ts resume runs/sql-tree <run-id>
```

## Harbor Integration

```bash
# Import a Harbor task using Python 3.11+ for task.toml and a local verifier for tests/test.sh
node scripts/import-harbor.mjs <harbor-task-dir> <out-case-dir> --model step-5 --effort xhigh

# Run Harbor adapter unit tests (SpecTreeHarborAgent + HarborExecBridge under adapters/harbor/)
python3 -m unittest discover -s adapters/harbor/tests -v
```

- Private-root scoring and corpus exports require `feedback === 'private'` and `verifierOrigin === 'root-oracle'` (`hasPrivateOracle`). To exclude historical non-authoritative verifiers (such as older Harbor delivery-only upload checks) when exporting older stores, pass their immutable `sha256:` digests in `excludedVerifiers` in the `scripts/corpus.mjs` manifest.
- Root-oracle verifiers mount writable `/logs/verifier` and parse optional Harbor `reward.json` / `reward.txt` into `VerifierReceipt.reward` and `VerifierReceipt.metrics`. A numeric `reward` field takes priority, followed by `reward.txt` and a single numeric JSON metric. Ambiguous or malformed reward files produce execution errors. Child `planner-spec` verifiers use binary exit `0`/`10`.
- External container execution uses `SandboxBackend` (`--exec-bridge <url>` or `SINGULARITY_SANDBOX_EXEC_URL` + `SINGULARITY_SANDBOX_EXEC_TOKEN`). `SpecTreeHarborAgent` uses a public delivery check before upload and marks it `verification_scope=delivery-only`. Harbor performs the independent evaluation. The local delivery check is excluded from private-root RSI and SFT evidence.
- Both Harbor entry points use a 16,384-token output allowance per `step-5` request. Existing task files specify `config.models.<role>.outputTokens`. Admission reserves the full allowance plus the input against the shared budget.

## Paired Evaluation and Corpus Export

```bash
# Optional calibration check on positive and negative controls (single-task protocol)
node scripts/calibrate.mjs <single-task-protocol.json> runs/calibration pass=<golden-dir> fail=<bad-dir>

# Freeze and execute paired spec-tree vs leaf-only trials
node scripts/paired.mjs cases/paired.json runs/paired-study
node scripts/report.mjs runs/paired-study

# Export offline training corpora (trajectories, requests, SFT, same-prefix DPO preferences)
node scripts/corpus.mjs runs/paired-study/corpus-input.json runs/paired-study/dataset

# Ablate child deliveries against a passing composite root oracle
node scripts/ablate.mjs runs/paired-study <composite-pass-run-id> runs/ablation-check
```

## Method RSI Cycle

```bash
# Single-run proposal (optional Pareto --frontier <frontier.json>) & paired held-out CLI evaluation
node src/cli.ts rsi-propose runs/dev <dev-run-id> worker [more-dev-runs...] [--frontier <frontier.json>]
node src/cli.ts rsi-evaluate <base-store> <base-run> <cand-store> <cand-run> [...]

# Frozen cold-start RSI cycle (supports single-task fast path or multi-task development array + generations GEPA Pareto frontier) and independent audit
node scripts/rsi-cycle.mjs <protocol.json> runs/rsi-cycle
node scripts/audit-cycle.mjs runs/rsi-cycle
```

- A cold start uses empty task Methods. To continue from an earlier cycle, set the protocol's optional `method` to the path of its `active-method.json`, relative to the protocol. A confirmed cycle publishes the candidate. Rejection, rollback and unchanged outcomes publish the starting Method. The audit verifies the file against `result.activeRef`. Rerun the same cycle command after an interrupted trial to resume its original run under the frozen manifest. Ambiguous stages and uncommitted research proposals require inspection. Audits of legacy decisions show current rescoring separately.
- The researcher sees the development bottlenecks, staged partition outcomes and previous proposals from matching development runs. It can compare surviving and dominated Methods. Only frontier candidates can become parents. The cycle writes eligible SFT files for development trials only.
- Promotion requires at least one passing candidate, retention of previously accepted cases and their scalar rewards, plus one of three improvements. The candidate must pass more cases, use `< 0.9 * baseline.knownTokens` committed tokens, or halve revisions from at least two while keeping committed tokens at or below baseline known tokens. A separate transfer pair checks the provisional winner.
- Every dataset export excludes held-out families, verifies `rootEvidence` and CAS hashes, prevents private-oracle leakage into failure digests (`toolSummary` forensics, `deliveries`, and `partitions`), classifies `malformed-tool-args` separately from `incomplete` traces via `traceValidity()`, excludes `superseded` sessions and ambiguous continuations, and generates same-prefix `preferences.jsonl` across root leaves, child workers, and planner roles when initial prompts and tool schemas match.
- Paired studies (`scripts/paired.mjs` & `scripts/report.mjs`) support protocol-declared `readonly` mounts, preserve recoverable arm execution errors (`budget`, `execution-error`, `verifier-error`), and report mutation catch, dual-replay repair, and root recovery metrics alongside `pairs.csv`.

# Spec-Tree

Spec-Tree evaluates autonomous hierarchical software engineering against independent black-box contracts. A Planner inspects public inputs and decides whether to commit a leaf directly (`commit_leaf`) or partition (`commit_partition`) into dependency-ordered child tasks with frozen interfaces and planner-authored verifiers (`commit_verifier`). Child verifiers undergo syntax checks, candidate-independent fixture preflight, and invalid-stub probes at admission, while `commit_repair` enforces replay checks and rejects no-op repairs with identical failure output. Workers run in isolated Linux bubblewrap sandboxes, verify near-miss mutations on child tasks (`submit`), escalate local spec flaws or upstream defects (`report_spec_conflict`, `reopen_child`, `reopen_upstream`, `request_split`) while within `maxRevisions` (with cap exhaustion disclosed), integrate child deliverables, and receive bounded private root-oracle retry feedback without leaking oracle logs.

Every session, LLM request, tool trace, CAS blob, delivery, and verification receipt is persisted in SQLite (`spec-tree.sqlite`) + content-addressed objects (`objects/`).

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
# Single Spec-Tree run vs single-Worker baseline (--mode leaf-only)
node src/cli.ts run cases/mini-sql-engine/case.json --out runs/sql-tree
node src/cli.ts run cases/mini-sql-engine/case.json --mode leaf-only --out runs/sql-leaf

# Inspect run tree, partition usage, and cost breakdown
node src/cli.ts inspect runs/sql-tree <run-id>

# Export attributed SFT trajectories (or resume an interrupted run)
node src/cli.ts export-sft runs/sql-tree <run-id> --eligible-only
node src/cli.ts resume runs/sql-tree <run-id>
```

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
# Single-run proposal & paired held-out CLI evaluation
node src/cli.ts rsi-propose runs/dev <dev-run-id> [more-dev-runs...] worker
node src/cli.ts rsi-evaluate <base-store> <base-run> <cand-store> <cand-run> [...]

# Full frozen cold-start RSI cycle (development -> propose -> held-out eval -> transfer) and independent audit
node scripts/rsi-cycle.mjs <protocol.json> runs/rsi-cycle
node scripts/audit-cycle.mjs runs/rsi-cycle
```

- Candidate Method promotion requires zero regressions on previously passing held-out cases, at least one passing candidate run, and either strictly higher root passes, `>= 10%` conservative token reduction (`candidate.committedTokens < 0.9 * baseline.knownTokens`), or `>= 50%` revision reduction (`baseline.revisions >= 2` and `candidate.revisions <= floor(baseline.revisions / 2)`) at non-increasing conservative tokens (`candidate.committedTokens <= baseline.knownTokens`). Equal-pass pairs with unknown-token requests only promote if those conservative bounds hold.
- Every dataset export excludes held-out families, verifies `rootEvidence` and CAS hashes, prevents private-oracle leakage into failure digests (`toolSummary` forensics, `deliveries`, and `partitions`), classifies `malformed-tool-args` separately from `incomplete` traces via `traceValidity()`, excludes `superseded` sessions and ambiguous continuations, and generates same-prefix `preferences.jsonl` across root leaves, child workers, and planner roles when initial prompts and tool schemas match.
- Paired studies (`scripts/paired.mjs` & `scripts/report.mjs`) support protocol-declared `readonly` mounts, preserve recoverable arm execution errors (`budget`, `execution-error`, `verifier-error`), and report mutation catch, dual-replay repair, and root recovery metrics alongside `pairs.csv`.

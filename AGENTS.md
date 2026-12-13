# Singularity Spec-Tree engineering rules

## Runtime

- Keep one production path per mechanism. Compare Git revisions or short-lived
  experiment branches. Keep A/B switches out of `RunConfig`.
- When adopting a candidate, remove the superseded implementation, tool schema,
  prompt, and config together. Keep unrelated experiments out of the patch.
- Apply partitioning, child verification, and repair at every supported depth.
  The independent root oracle may have distinct visibility and final authority.
- Keep task-specific child-output bindings, hand-authored child checkers, and
  pass/reject fixtures out of the general runtime. Use them in isolated controls.
- Preserve verified upstream deliveries and their immutable references on resume.
  Shared interfaces are fixed once a partition activates. Repair is local.
- Reuse existing SDK, store, and sandbox contracts. Remove unused schema fields
  and keep execution errors distinct from deliberate verifier rejection.
- Target 400 lines per production source file, with a maximum of 500 lines.
  During Gate 1, reduce existing oversized files and add the lint limit as
  soon as the current source fits it. Never add a new oversized source file.

## Evidence

- Autonomous capability evidence starts with only a public task, static inputs,
  and an independent private root oracle. Label runs with operator-supplied
  partitions, checkers, child fixtures, or deliveries as controlled tests.
- Run a real model for every reviewable increment on the path it changes.
  Preserve the recorded reasoning, tool calls/results, request statuses, usage,
  artifacts, and root receipt in the run store. Review the trace for failures,
  redundant calls, and whether execution actually reached the changed path.
- Freeze inputs, oracle, model, and budgets across A/B arms. Record the exact
  revision, case, command, root verdict, and trace findings under `runs/`.
  Report transport interruption, budget exhaustion, and root rejection separately.
- Treat mocks and replay as regression tests. A real run that misses the
  affected path is smoke evidence. It cannot close that path's acceptance gate.

## Stage gates

1. Clean the core. Consolidate partitioning, remove case-specific runtime hooks,
   separate Planner and Worker from scheduling, and fix shared interfaces,
   Planner Method projection, and SFT session-to-delivery attribution.
2. Establish net value. Run multiple paired Spec-Tree versus single-Worker trials
   on two or three independent, unscaffolded mid-size tasks. Show reproducible
   root-pass or cost improvements with comparable evidence.
3. Close one cold-start RSI cycle. Propose, evaluate frozen held-out pairs,
   persist adoption, and use the adopted Method on the next run. Show held-out gain.
4. Resume the full-chip and online RL work after Gates 1–3 and after the external
   RTL fixes and independent CosyVoice oracle are ready.

## Repository

- Keep generic runtime code, focused tests, and minimal generic cases in the
  framework. Put hardware debugging and benchmark assets with their owners,
  and experimental traces and generated deliveries under `runs/`.
- Use one integration line. Fold in validated experiments and retire disposable
  branches after keeping their evidence. Preserve worktrees with pending edits.
- Keep rolling status in `PLAN.md`. Keep experimental detail with each run.

## Before committing

- Run `pnpm typecheck && pnpm lint && pnpm test` and finish the relevant live run.
- For config, task, or session changes, check the affected `resume`,
  `export-sft`, and RSI entry points with frozen data.
- Record the live run path, result, and observed failure or improvement in the
  commit. For a new abstraction, identify what it replaced.

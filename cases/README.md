# Plugging In Externally Verified Root Tasks

Benchmark providers supply only the public task specification, static inputs, and an independent private root oracle. Copy [smoke-sum](smoke-sum/case.json) as a starting template (see also [mini-sql-engine](mini-sql-engine/case.json) and [multi-component-suite](multi-component-suite/case.json)).

1. Populate `case.json` with `name`, `goal`, `outputs`, `inputsDir`, and `config`. Specify observable behavior, interfaces, permitted representations, error handling, and relative output paths under `/work` in `goal`. Put public dependencies in `inputsDir`.
2. Set `feedback` to `"private"`. Point `verifier.dir` to an independent directory (resolved relative to `case.json`), and set `verifier.command` as an argv array such as `["/runtime/python3", "/verifier/verify.py"]`. Keep hidden tests, reference answers, and oracle code inside `verifier.dir`.
3. Root verifiers read candidate artifacts from `/candidate`, read public inputs from `/input`, and write temporary scratch files under `/work`. Follow the unified exit-code contract: exit `0` on pass, exit `10` on deliberate rejection, and keep unexpected script errors as non-10 exits. Configure `timeoutMs` appropriately and calibrate both known-good and known-bad samples before running evaluations.
4. Run from the repository root with a fresh `--out` directory per batch. Autonomous runs must generate partitions, child verifiers, and repairs without operator-supplied scaffolding; runs with human-authored child partitions or verifiers must be labeled as controlled tests.

```bash
source ./env.sh
node src/cli.ts run cases/smoke-sum/case.json --mode spec-tree --out runs/root-example
```

Inspect run results and usage with `node src/cli.ts inspect runs/root-example <runId>`.

## Multi-Task Research Protocols

Assign benchmark tasks across disjoint `development`, `heldOut`, and `followUp` task families under identical models, budgets, and initial Methods. Keep protocol paths relative to the protocol JSON file:

```json
{
  "role": "planner",
  "development": [{ "family": "dev", "file": "dev/case.json" }],
  "heldOut": [
    { "family": "eval-a", "file": "a/case.json" },
    { "family": "eval-b", "file": "b/case.json" }
  ],
  "followUp": { "family": "transfer", "file": "transfer/case.json" }
}
```

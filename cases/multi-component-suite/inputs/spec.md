# Multi-Component Event Analytics Suite Specification

Deliver a complete, self-contained Python 3 (standard library only, Python 3.6+ compatible) event analytics suite consisting of **three independently usable packages** plus an integrated **pipeline CLI** under `suite/`:

## Public Deliverables (all under `suite/`)

### 1. Binary Log Codec (`suite/codec/`)
Entry module: `suite/codec/codec.py` exposing CLI:
- `python3 suite/codec/codec.py encode --in <events.jsonl> --out <log.bin>`
- `python3 suite/codec/codec.py decode --in <log.bin> --out <events.jsonl>`
- `python3 suite/codec/codec.py verify --in <log.bin>` (exits 0 if framing + CRC32 checksums are valid, exits non-zero on any corrupted/truncated byte)
Wire format contract:
- File magic header: 8 bytes `b"EVLOG001"`
- Sequence of framed records: `[uint32_be payload_len][uint32_be crc32_ieee][payload_bytes]`
- Each payload is canonical UTF-8 JSON of one event object `{ts: int, tenant: str, event: str, latency_ms: float, status: int, tags: list[str]}` compressed with `zlib`.
- `encode` must validate required fields and reject malformed input with non-zero exit code.
- `decode` must verify magic + every record's CRC32 and reject truncated/corrupted streams with non-zero exit code.

### 2. Partitioned Time-Window Store & Indexer (`suite/store/`)
Entry module: `suite/store/store.py` exposing CLI:
- `python3 suite/store/store.py ingest --in <events.jsonl> --db-dir <dir>`
- `python3 suite/store/store.py query --db-dir <dir> --tenant <t> --from-ts <int> --to-ts <int> [--status <int>] [--tag <str>]`
Behavior contract:
- Partitions events on disk by `(tenant, hour_bucket)` where `hour_bucket = ts // 3600`, writing an explicit `manifest.json` index inside `<db-dir>` with per-partition min/max `ts`, event counts, and partition file paths.
- `ingest` is **idempotent** by `(tenant, ts, event, latency_ms, status)` deduplication (re-ingesting the same file twice must not duplicate events).
- `query` prunes partitions using `manifest.json` (must not scan irrelevant tenants/hours), returns JSON array of matching events sorted deterministically by `(ts, event, status, latency_ms)` on stdout.

### 3. Anomaly & SLA Report Engine (`suite/analytics/`)
Entry module: `suite/analytics/report.py` exposing CLI:
- `python3 suite/analytics/report.py analyze --in <events.jsonl> --rules <rules.json> --out <report.json>`
Behavior contract:
- Computes per-tenant metrics: `count`, `error_rate` (fraction with `status >= 500`), `p50_ms`, `p95_ms`, `p99_ms` (nearest-rank percentile: `sorted_vals[max(0, math.ceil(p * n) - 1)]`).
- Evaluates SLA rules from `<rules.json>` (`{max_error_rate, max_p95_ms, spike_factor}`) and flags:
  - `sla_breaches`: tenants exceeding `max_error_rate` or `max_p95_ms`
  - `latency_spikes`: individual events where `latency_ms > spike_factor * tenant_p50_ms` (when `tenant_p50_ms > 0`)
- Emits deterministic JSON report `{tenants: {...}, sla_breaches: [...], latency_spikes: [...]}` with sorted keys/lists.

### 4. End-to-End Integrated Pipeline CLI (`suite/pipeline.py`)
Entry: `python3 suite/pipeline.py run --raw <events.jsonl> --rules <rules.json> --workdir <dir> --out-report <report.json>`
- Runs the full chain using the three components above:
  1. `codec` encodes raw events to `<workdir>/archive.bin`, verifies `<workdir>/archive.bin`, and decodes to `<workdir>/decoded.jsonl`
  2. `store` ingests `<workdir>/decoded.jsonl` into `<workdir>/db`
  3. Queries all tenants in `[--from-ts, --to-ts]` (optional flags, defaulting to full range) from `<workdir>/db` and feeds the materialized result into `analytics` to produce `<out-report>` plus `<workdir>/pipeline_summary.json` containing `{archive_bytes, decoded_count, db_partitions, report_path}`.

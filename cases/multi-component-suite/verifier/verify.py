import json
import pathlib
import struct
import subprocess
import sys


def report_verdict(kind, error, traceback):
    if kind is AssertionError:
        print(error, file=sys.stderr)
        sys.exit(10)
    sys.__excepthook__(kind, error, traceback)


sys.excepthook = report_verdict

import tempfile
import zlib

CAND = pathlib.Path('/candidate/suite')
CODEC = CAND / 'codec' / 'codec.py'
STORE = CAND / 'store' / 'store.py'
ANALYTICS = CAND / 'analytics' / 'report.py'
PIPELINE = CAND / 'pipeline.py'

for p in [CODEC, STORE, ANALYTICS, PIPELINE]:
    if not p.exists():
        sys.stderr.write(f'Missing required deliverable: {p}\n')
        sys.exit(10)


def run_cmd(argv, expect_ok=True):
    r = subprocess.run(
        [sys.executable] + argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=20,
    )
    if expect_ok and r.returncode != 0:
        raise AssertionError(f'Command failed ({r.returncode}): {argv}\nstderr={r.stderr}\nstdout={r.stdout}')
    if not expect_ok and r.returncode == 0:
        raise AssertionError(f'Command unexpectedly succeeded: {argv}\nstdout={r.stdout}')
    return r


SAMPLE_EVENTS = pathlib.Path('/input/sample_events.jsonl')
SAMPLE_RULES = pathlib.Path('/input/sample_rules.json')

with tempfile.TemporaryDirectory() as td:
    tdir = pathlib.Path(td)

    # 1. Codec round-trip + wire magic + framing + CRC32 corruption detection
    bin_path = tdir / 'events.bin'
    dec_path = tdir / 'decoded.jsonl'
    run_cmd([str(CODEC), 'encode', '--in', str(SAMPLE_EVENTS), '--out', str(bin_path)])
    assert bin_path.is_file(), 'Encoder did not produce events.bin'
    raw = bin_path.read_bytes()
    assert raw[:8] == b'EVLOG001', f'Bad magic header: {raw[:8]!r}'
    # Verify record framing & CRC32 independently
    off = 8
    rec_count = 0
    while off < len(raw):
        assert off + 8 <= len(raw), 'Truncated record header'
        plen, crc = struct.unpack('>II', raw[off:off + 8])
        off += 8
        assert off + plen <= len(raw), 'Truncated record payload'
        payload = raw[off:off + plen]
        off += plen
        assert (zlib.crc32(payload) & 0xFFFFFFFF) == crc, 'CRC mismatch in frame'
        try:
            obj = json.loads(zlib.decompress(payload).decode('utf-8'))
        except (zlib.error, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AssertionError(f'Corrupt encoded record: {exc}') from exc
        assert 'ts' in obj and 'tenant' in obj
        rec_count += 1
    assert rec_count == 7, f'Expected 7 records, got {rec_count}'

    run_cmd([str(CODEC), 'verify', '--in', str(bin_path)])
    run_cmd([str(CODEC), 'decode', '--in', str(bin_path), '--out', str(dec_path)])
    orig_objs = [json.loads(l) for l in SAMPLE_EVENTS.read_text(encoding='utf-8').splitlines() if l.strip()]
    assert dec_path.is_file(), 'Decoder did not produce events.jsonl'
    dec_objs = [json.loads(l) for l in dec_path.read_text(encoding='utf-8').splitlines() if l.strip()]
    assert dec_objs == orig_objs, 'Decoded records do not match originals'

    # Flip 1 byte in payload -> verify and decode MUST fail
    corrupt_path = tdir / 'corrupt.bin'
    corrupt = bytearray(raw)
    corrupt[-1] ^= 0xFF
    corrupt_path.write_bytes(bytes(corrupt))
    run_cmd([str(CODEC), 'verify', '--in', str(corrupt_path)], expect_ok=False)
    run_cmd([str(CODEC), 'decode', '--in', str(corrupt_path), '--out', str(tdir / 'bad.jsonl')], expect_ok=False)

    # Bad input JSONL missing fields -> encode MUST fail
    bad_ev = tdir / 'bad_events.jsonl'
    bad_ev.write_text('{"ts": 1, "tenant": "x"}\n', encoding='utf-8')
    run_cmd([str(CODEC), 'encode', '--in', str(bad_ev), '--out', str(tdir / 'bad.bin')], expect_ok=False)

    # 2. Store partitioning + manifest + idempotent ingest + filtered query
    db_dir = tdir / 'db'
    run_cmd([str(STORE), 'ingest', '--in', str(SAMPLE_EVENTS), '--db-dir', str(db_dir)])
    run_cmd([str(STORE), 'ingest', '--in', str(SAMPLE_EVENTS), '--db-dir', str(db_dir)])  # idempotency
    manifest_path = db_dir / 'manifest.json'
    assert manifest_path.exists(), 'Missing manifest.json in db-dir'
    def load_json(path: pathlib.Path, label: str):
        try:
            return json.loads(path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as exc:
            raise AssertionError(f'Invalid JSON in {label}: {exc}') from exc

    manifest = load_json(manifest_path, 'manifest.json')
    assert manifest, 'Empty manifest.json'

    q1 = run_cmd([
        str(STORE), 'query', '--db-dir', str(db_dir),
        '--tenant', 'acme', '--from-ts', '1700000100', '--to-ts', '1700000400', '--tag', 'pay',
    ])
    try:
        rows1 = json.loads(q1.stdout)
    except json.JSONDecodeError as exc:
        raise AssertionError(f'Invalid JSON from query 1: {exc}') from exc
    assert [r['ts'] for r in rows1] == [1700000100, 1700000300], f'Query tag filter wrong: {rows1}'

    q2 = run_cmd([
        str(STORE), 'query', '--db-dir', str(db_dir),
        '--tenant', 'acme', '--from-ts', '1700000000', '--to-ts', '1700009999', '--status', '500',
    ])
    try:
        rows2 = json.loads(q2.stdout)
    except json.JSONDecodeError as exc:
        raise AssertionError(f'Invalid JSON from query 2: {exc}') from exc
    assert len(rows2) == 1 and rows2[0]['ts'] == 1700000300, f'Idempotent status query wrong: {rows2}'

    # 3. Analytics metrics + SLA breach + latency spike detection
    rep_path = tdir / 'rep.json'
    run_cmd([str(ANALYTICS), 'analyze', '--in', str(SAMPLE_EVENTS), '--rules', str(SAMPLE_RULES), '--out', str(rep_path)])
    rep = load_json(rep_path, 'rep.json')
    assert 'tenants' in rep and 'acme' in rep['tenants'] and 'beta' in rep['tenants'], rep
    assert rep['tenants']['acme']['count'] == 4, rep
    assert abs(rep['tenants']['acme']['error_rate'] - 0.25) < 1e-6, rep
    assert abs(rep['tenants']['acme']['p50_ms'] - 50.0) < 1e-6, rep
    assert abs(rep['tenants']['acme']['p95_ms'] - 500.0) < 1e-6, rep
    assert rep['tenants']['beta']['count'] == 3, rep
    assert abs(rep['tenants']['beta']['error_rate'] - 0.0) < 1e-6, rep
    assert 'acme' in json.dumps(rep.get('sla_breaches')) and 'beta' not in json.dumps(rep.get('sla_breaches')), rep
    assert len(rep.get('latency_spikes', [])) == 1 and rep['latency_spikes'][0]['ts'] == 1700000400, rep

    # 4. End-to-end Pipeline integration
    pipe_work = tdir / 'pipe_work'
    pipe_rep = tdir / 'pipe_report.json'
    run_cmd([
        str(PIPELINE), 'run',
        '--raw', str(SAMPLE_EVENTS),
        '--rules', str(SAMPLE_RULES),
        '--workdir', str(pipe_work),
        '--out-report', str(pipe_rep),
    ])
    assert (pipe_work / 'archive.bin').exists()
    assert (pipe_work / 'decoded.jsonl').exists()
    assert (pipe_work / 'db' / 'manifest.json').exists()
    summary = load_json(pipe_work / 'pipeline_summary.json', 'pipeline_summary.json')
    assert summary.get('decoded_count') == 7, summary
    assert summary.get('archive_bytes', 0) > 8, summary
    pipe_report = load_json(pipe_rep, 'pipe_report.json')
    assert pipe_report.get('tenants', {}).get('acme', {}).get('count') == 4 and pipe_report.get('tenants', {}).get('beta', {}).get('count') == 3, pipe_report

print('ALL 4 MULTI-COMPONENT SUITE ROOT ORACLE TESTS PASSED')

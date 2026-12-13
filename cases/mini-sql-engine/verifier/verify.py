import json
import pathlib
import subprocess
import sys


def report_verdict(kind, error, traceback):
    if kind is AssertionError:
        print(error, file=sys.stderr)
        sys.exit(10)
    sys.__excepthook__(kind, error, traceback)


sys.excepthook = report_verdict

import tempfile
import time

CLI = pathlib.Path('/candidate/engine/cli.py')
if not CLI.exists():
    sys.stderr.write('Missing /candidate/engine/cli.py\n')
    sys.exit(10)

SAMPLE = pathlib.Path('/input/sample_data')


def run_q(data_dir: pathlib.Path, query: str, expect_ok: bool = True):
    t0 = time.perf_counter()
    p = subprocess.run(
        [sys.executable, str(CLI), '--data-dir', str(data_dir), '--query', query],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=15,
    )
    dt = time.perf_counter() - t0
    if expect_ok:
        if p.returncode != 0:
            raise AssertionError(f'Query failed ({p.returncode}): {query}\nstderr={p.stderr}')
        try:
            data = json.loads(p.stdout)
        except json.JSONDecodeError as exc:
            raise AssertionError(f'Invalid JSON stdout for query {query}: {exc}') from exc
        assert isinstance(data, dict) and 'columns' in data and 'rows' in data, f'Bad JSON shape: {data!r}'
        return data, dt
    if p.returncode == 0:
        raise AssertionError(f'Expected failure for invalid query: {query}\nstdout={p.stdout}')
    if not p.stderr.strip():
        raise AssertionError(f'Expected diagnostic on stderr for invalid query: {query}')
    return None, dt


# 1. WHERE precedence + IN + LIKE + ORDER BY + LIMIT/OFFSET
res, _ = run_q(
    SAMPLE,
    "SELECT name, region FROM users WHERE (region = 'us' OR region = 'eu') AND name LIKE '%e%' ORDER BY name ASC LIMIT 2 OFFSET 1",
)
assert res['columns'] == ['name', 'region'], res
assert res['rows'] == [['Eve', 'eu']], f'Test 1 failed: {res}'

# 2. NULL handling with IS NULL and comparisons
res, _ = run_q(SAMPLE, 'SELECT name FROM users WHERE tier IS NULL')
assert res['rows'] == [['Dave']], f'Test 2 failed: {res}'

res, _ = run_q(SAMPLE, "SELECT name FROM users WHERE tier != 'gold' ORDER BY id ASC")
assert res['rows'] == [['Bob'], ['Eve']], f'Test 2b NULL comparison failed: {res}'

# 3. LEFT JOIN + GROUP BY + COUNT(*) vs COUNT(col) + SUM + HAVING + ORDER BY
res, _ = run_q(
    SAMPLE,
    """
    SELECT u.region, COUNT(*) AS order_rows, COUNT(o.amount) AS priced_orders, SUM(o.amount) AS total
    FROM users u
    LEFT JOIN orders o ON u.id = o.user_id
    GROUP BY u.region
    HAVING COUNT(o.amount) >= 1
    ORDER BY total DESC, u.region ASC
    """,
)
assert res['columns'] == ['region', 'order_rows', 'priced_orders', 'total'], res
assert res['rows'] == [
    ['us', 4, 3, 400.5],
    ['eu', 2, 2, 80.0],
], f'Test 3 failed: {res}'

# 4. INNER JOIN + WHERE + AVG + alias
res, _ = run_q(
    SAMPLE,
    """
    SELECT u.name, AVG(o.amount) AS avg_amt
    FROM orders o
    INNER JOIN users u ON o.user_id = u.id
    WHERE o.status = 'paid' AND o.amount IS NOT NULL
    GROUP BY u.name
    ORDER BY avg_amt DESC
    """,
)
assert res['rows'][0][0] == 'Carol' and abs(res['rows'][0][1] - 200.0) < 1e-6, res
assert res['rows'][1][0] == 'Alice' and abs(res['rows'][1][1] - 100.25) < 1e-6, res
assert res['rows'][2][0] == 'Eve' and abs(res['rows'][2][1] - 30.0) < 1e-6, res

# 5. Aggregate over empty non-null set returns null for SUM/MIN/MAX/AVG and 0 for COUNT(col)
res, _ = run_q(
    SAMPLE,
    "SELECT COUNT(*) AS n, COUNT(amount) AS non_null, SUM(amount) AS s, MIN(amount) AS mn FROM orders WHERE order_id = 105",
)
assert res['rows'] == [[1, 0, None, None]], f'Test 5 failed: {res}'

# 6. Error diagnostics on bad SQL and unknown columns
run_q(SAMPLE, 'SELECT nonexistent FROM users', expect_ok=False)
run_q(SAMPLE, 'SELECT FROM WHERE', expect_ok=False)

# 7. Hash-join performance & correctness on 5000 x 5000 rows
with tempfile.TemporaryDirectory() as td:
    tdir = pathlib.Path(td)
    with (tdir / 'left_t.csv').open('w', encoding='utf-8') as f:
        f.write('k,v1\n')
        for i in range(5000):
            f.write(f'{i},{i * 2}\n')
    with (tdir / 'right_t.csv').open('w', encoding='utf-8') as f:
        f.write('k,v2\n')
        for i in range(2500, 7500):
            f.write(f'{i},{i * 3}\n')
    res, dt = run_q(
        tdir,
        'SELECT COUNT(*) AS matched, SUM(l.v1) AS s1, SUM(r.v2) AS s2 FROM left_t l INNER JOIN right_t r ON l.k = r.k',
    )
    expected_k_sum = sum(range(2500, 5000))
    assert res['rows'] == [[2500, expected_k_sum * 2, expected_k_sum * 3]], f'Test 7 wrong result: {res}'
    assert dt < 5.0, f'Hash join too slow: {dt:.2f}s'

print(f'ALL 7 ROOT ORACLE TESTS PASSED (5000x5000 join in {dt:.2f}s)')

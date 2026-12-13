# Mini Relational Query Engine Specification

Build a self-contained Python 3 (standard library only) relational query engine package under `engine/` with CLI entry `engine/cli.py`.

## CLI Contract
`python3 engine/cli.py --data-dir <dir> --query "<SQL>"`
- Loads every `.csv` and `.jsonl` file in `<dir>` as a table named by the file stem (case-insensitive table lookup).
- Prints a single JSON object to stdout on success (exit 0):
  `{"columns": [...], "rows": [[...], ...]}`
- On any syntax error, unknown table/column, ambiguous column, or type error: prints a non-empty diagnostic to stderr and exits with a non-zero exit code.

## Supported SQL Subset (case-insensitive keywords)
1. **SELECT list**: `*`, `table.*`, column references (`col`, `t.col`), aliases (`AS name`), and aggregates (`COUNT(*)`, `COUNT(col)`, `SUM(col)`, `AVG(col)`, `MIN(col)`, `MAX(col)`).
2. **FROM + JOIN**: single table or chained `INNER JOIN` / `LEFT JOIN` with `ON left_col = right_col` and optional table aliases (`FROM orders o INNER JOIN users u ON o.user_id = u.id`).
3. **WHERE**: arbitrary parenthesized boolean expressions with `AND`, `OR`, `NOT`, comparisons (`=`, `!=`, `<>`, `<`, `<=`, `>`, `>=`), `IS NULL`, `IS NOT NULL`, `IN (lit, ...)`, and `LIKE 'pattern'` (`%` and `_` wildcards).
   - SQL three-valued NULL semantics: comparisons with NULL evaluate to NULL (falsy in WHERE/HAVING); `IS NULL` / `IS NOT NULL` evaluate to TRUE/FALSE.
4. **GROUP BY & HAVING**: grouping by one or more columns; HAVING filters groups using aggregates or grouped columns; `COUNT(col)` ignores NULLs while `COUNT(*)` counts all rows; `SUM/AVG/MIN/MAX` ignore NULLs and return `null` on empty non-null sets; `AVG` returns float (or `null`).
5. **ORDER BY & LIMIT / OFFSET**: multi-key `ASC`/`DESC` (NULLs sort last in ASC, first in DESC); deterministic stable order; `LIMIT n [OFFSET m]`.
6. **Type inference for CSV**: empty cell -> `null`, integer literals -> `int`, decimal floats -> `float`, `true`/`false` (case-insensitive) -> `bool`, otherwise `str`. JSONL keeps native JSON types.
7. **Performance**: Joins must use hash join (not $O(N \cdot M)$ nested loops) so a 5,000 x 5,000 join finishes well under 2 seconds.

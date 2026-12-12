# 05 Wide table pitfalls

## Goal

Reproduce, on small synthetic data, the problems that hit this project (or could have), and apply the fix for each. Every one of these was reproduced with duckdb 2.0.1 on Windows before it was written here.

## Setup

Create `work/ex05.py`, or one small script per pitfall. Some of these crash the Python process, so run those in a child process:

```python
import subprocess, sys
r = subprocess.run([sys.executable, "exercises/duckdb/work/ex05_crash.py", "900"],
                   capture_output=True, text=True)
print(r.returncode, r.stdout, r.stderr)
```

## Pitfall 1: one huge expression kills the process with no error

On this project, one SQL expression that added up about 1,000 per-column null checks crashed DuckDB without a message.

**Reproduce.** In `ex05_crash.py`, take the number of columns `K` from `sys.argv`. Build an in-memory table of 20,000 rows, `Id`, and `K` float columns `c0 ... c{K-1}`, each NULL 80% of the time. Then build, in Python, one expression and run it:

```python
expr = " + ".join(f"(c{j} is null)::int" for j in range(K))
con.execute(f"select avg({expr}) from w").fetchall()
```

Print something before and after the query. Run it in a child process for `K` = 700, 800, 900 and 1,000.

**What you should see** (checked run):

- 700 and 800: works.
- 850 and 900: the child process dies. Nothing after "built" is printed, there is no traceback, and the return code is `3221225725` (hex `0xC00000FD`, a Windows stack overflow). In Jupyter this would look like a dead kernel.
- 1,000: a clean `ParserException: Max expression depth limit of 1000 exceeded`.

The exact threshold depends on the machine and query. The Bosch numeric table has about 970 columns, right inside the danger zone. Raising `max_expression_depth` as the error suggests makes the 1,000 case crash too.

**Fix.** Never build one expression over all columns. Two shapes that worked on 1,000 columns:

- Per column: one aggregate per column with a star expression, one result row:

  ```sql
  select count(columns(* exclude (Id))) from w
  ```

  This took about 0.08 s here.
- Per row: unpivot, then group by `Id`. `unpivot` drops NULLs, so `count(*)` per `Id` is the number of present values. About 0.6 s here.

**Check**: the per-row present counts average about 200 for `K = 1000` (20% of 1,000), and their total equals the sum of the per-column counts.

## Pitfall 2: `summarize` rounds `null_percentage`

**Reproduce.** Create a table of 1,000,000 rows with a column `x` that is present only when `i % 30000 = 0` (34 values), and a column `y` that is NULL a third of the time. Run `summarize` on it.

**What you should see**: `x` shows `null_percentage` of `100.00`, although 34 values exist. Its `count` is 1,000,000, because `count` here is the row count. The column type of `null_percentage` is `DECIMAL(9,2)`.

**Why it matters**: on the Bosch data, a column with a few hundred present values out of 1.18 million looks "100% empty". If you drop columns by `null_percentage = 100`, you drop columns that have data. Rare features can be exactly the ones tied to rare failures.

**Fix.** Compute the count yourself: `count(columns(*))` as in pitfall 1, or read `stats_null_count` from `parquet_metadata(...)` and sum it over row groups.

**Check**: your own count for `x` is 34, and your own null share is `99.9966`%.

## Pitfall 3: relations have no `fetchone()`

**Reproduce.** `con.sql("select 1").fetchone()`.

**What you should see**: `AttributeError`, with a message saying a relation keeps no result between calls and suggesting `rel.limit(1).fetchall()`.

**Fix.** `con.sql(q).fetchall()[0]`, `rel.limit(1).fetchall()`, or `con.execute(q).fetchall()`. Do not copy `.fetchone()` patterns from older tutorials.

## Pitfall 4: an unfinished `execute()` blocks the connection

**Reproduce.**

```python
r = con.execute("select * from range(10)")
print(r.fetchone())
con.sql("select 1").fetchall()
```

**What you should see**: the last line raises `ResourceInUseException`. The message says the connection has an unfinished result from `execute()`. This happens even if the query returns a single row and you read it with one `fetchone()`.

Also try: after the error, does `con.execute("select 1").fetchall()` work? (It did on the checked run: a new `execute` replaces the pending result. `con.sql` does not.)

**Fix.** Read execute results to the end (`.fetchall()`), call `r.complete()` or `r.abort()` when you are done with a partly read result, or use a separate cursor (`con.cursor()`) for the second query.

**Check**: write a helper `scalar(con, sql)` that returns one value and leaves the connection usable. Assert that two calls in a row work.

## Pitfall 5: CSV type detection on mostly-empty columns

You saw the mild version in file 02: a column empty in the sniffed rows is read as `VARCHAR`. Here is the dangerous version.

**Reproduce.** Write a CSV with 100,000 rows: `Id`, and a column `c` that holds small integers (`i % 5`) in the first 60,000 rows and halves (`i % 5 + 0.5`) after that. Read it with plain `read_csv` and compute `sum(c)`. Then read it with `types = {'c': 'DOUBLE'}`.

**What you should see** (checked run): auto-detection types `c` as `BIGINT`. The halves are then **rounded without any error or warning** (`0.5` becomes `1`), and the sum is 240,000 instead of 220,000. With the explicit type the sum is 220,000, and 40,000 values are non-integers.

**Fix**, in order of preference:

1. Pass explicit `types` for every column you know. For Bosch, numeric features are `DOUBLE`, `Id` is `BIGINT`, `Response` is a small integer.
2. `sample_size = -1` makes the sniffer read the whole file. It fixed this case, at the cost of a slower read.
3. `all_varchar = true` to inspect raw values when you are unsure.

**Check**: assert the sum is 220,000 and `describe` shows `DOUBLE` for `c`.

## Pitfall 6: NaN is not NULL

**Reproduce.** Make `x = np.array([1.0, np.nan, np.nan])`. Write it to Parquet three ways:

- `pa.table({"a": pa.array(x)})`
- `pa.table({"a": pa.array(x, from_pandas=True)})`
- `pd.DataFrame({"a": x}).to_parquet(...)`

For each file, compute `count(a)`, the number of rows where `a is null`, the number where `isnan(a)`, `avg(a)` and `max(a)`.

**What you should see**: the first file stores NaN. `count(a)` is 3, nothing is NULL, and both `avg` and `max` are NaN (NaN sorts above every number in DuckDB). The other two store NULL: `count(a)` is 1 and `avg` is 1.0. `summarize` reports 0.00% null on the first file.

**Why it matters**: you build wide Parquet files from NumPy chunks (file 04). Forget `from_pandas=True` once and every "missing" statistic is wrong without an error.

**Fix.** Use `from_pandas=True`, or write from pandas. To repair inside SQL, `case when isnan(a) then null else a end`. Add a check that `count(*) filter (where isnan(col))` is zero for every column after each conversion.

## Not included

All five pitfalls from the project notes reproduced, so none were dropped. Pitfall 6 was added because it reproduced while preparing file 04.

## Explain in plain English

1. Why can one long SQL expression crash a process, and what shape of query avoids it?
2. Why is "drop columns with 100% nulls according to `summarize`" unsafe on this dataset?
3. What is the safe way to read a CSV whose schema you already know?
4. How would you detect a NaN-instead-of-NULL bug in a new Parquet file?

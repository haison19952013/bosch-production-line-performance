# 01 First steps

## Goal

Open a connection, run queries, get results back as Python objects and pandas DataFrames, query a DataFrame directly, and move data between CSV and Parquet. Inspect a file with `describe` and `summarize`, and know what their numbers mean.

## Setup

Create `exercises/duckdb/work/ex01.py`. Start with:

```python
import duckdb
import numpy as np
import pandas as pd

DATA = "exercises/duckdb/work/data"
con = duckdb.connect()  # in-memory database
```

All paths in SQL strings are relative to where you run the command (the repo root).

## Tasks

### 1. Three ways to get a result

Run `select 42 as x` and get the value back in three forms: a list of tuples, a pandas DataFrame, and a single Python int.

Syntax you need:

```python
rel = con.sql("select 42 as x")      # a relation: a query, not yet a result
rel.fetchall()                       # list of tuples
rel.df()                             # pandas DataFrame
con.execute("select ? + 1", [41]).fetchall()   # parameters with ?
```

Then try `rel.fetchone()` and read the error message.

**Check**: `rel.fetchall() == [(42,)]`, and the DataFrame has one column named `x`.

<details><summary>Hint</summary>

A relation keeps no result between calls. Each `.fetchall()` or `.df()` runs the query again. You can see this by calling `.fetchall()` twice on the same relation; both return the full result.

</details>

### 2. Query a pandas DataFrame by name

Build a DataFrame of 1,000 parts with a seeded NumPy generator: `Id` (0 to 999), `line` (integer 0 to 3), and `v` (normal floats, with about 30% set to `np.nan`).

Then, in SQL, count per line: all rows, and non-missing `v`. Refer to the DataFrame by its Python variable name inside the SQL string.

**Check**: for every line, the SQL count of `v` equals `df.groupby("line")["v"].count()`, and is smaller than the row count. Assert both.

<details><summary>Hint</summary>

`count(*)` counts rows. `count(v)` counts non-NULL values. DuckDB found your variable `df` by name in the calling scope (a "replacement scan"). pandas `NaN` in a float column arrived as SQL `NULL`, which is why `count(v)` skipped it. File 05 shows a case where NaN does *not* become NULL.

</details>

### 3. Write and read CSV and Parquet

Write the same DataFrame to `work/data/parts.csv` and `work/data/parts.parquet`. Do it two ways: once with a `COPY` statement, once with relation methods.

```sql
copy (select * from df) to 'exercises/duckdb/work/data/parts.parquet' (format parquet)
copy (select * from df) to 'exercises/duckdb/work/data/parts.csv' (header)
```

```python
rel.write_parquet(path)
rel.write_csv(path)
```

Read each back in SQL. Both of these work:

```sql
select count(*) from 'exercises/duckdb/work/data/parts.parquet'
select count(*) from read_csv('exercises/duckdb/work/data/parts.csv')
```

**Check**: row counts match the DataFrame, and the number of NULLs in `v` is identical in both files.

### 4. Look inside a Parquet file without reading the data

Run these three on your Parquet file and compare:

```sql
describe select * from 'exercises/duckdb/work/data/parts.parquet'
select * from parquet_schema('exercises/duckdb/work/data/parts.parquet')
select path_in_schema, num_values, stats_null_count
from parquet_metadata('exercises/duckdb/work/data/parts.parquet')
```

**Check**: `stats_null_count` for `v` equals your NULL count from task 3.

<details><summary>Hint</summary>

`parquet_metadata` reads only the file footer. The null count is stored per column chunk (per row group). For a file with several row groups you get several rows per column and must sum them.

</details>

### 5. `summarize` and what its columns mean

Run `summarize` on the Parquet file and print it as a DataFrame.

```python
con.sql("summarize select * from 'exercises/duckdb/work/data/parts.parquet'").df()
```

Look at the `count` column for `v`. Is it the number of non-missing values?

**Check**: assert that `count` for `v` equals the total number of rows, not the non-NULL count. Then assert that `null_percentage` for `v` agrees with your own `100 * nulls / rows` to two decimals.

<details><summary>Hint</summary>

In duckdb 2.0.1, `summarize`'s `count` is the row count. The missing share is in `null_percentage`, which is rounded to two decimals. File 05 shows why that rounding matters on this project.

</details>

### 6. A database file (optional)

Open `duckdb.connect("exercises/duckdb/work/data/ex01.duckdb")`, create a table from your DataFrame, close the connection, reopen it, and query the table.

**Check**: `show tables` lists your table after reopening.

Keep database files under `work/data/`. `.duckdb` files are not in `.gitignore`; only the `data/` folder rule protects them.

## Explain in plain English

1. What is the difference between `con.sql(...)` and `con.execute(...)`? When does each one run the query?
2. Why did `count(v)` differ from `count(*)` in task 2, and why does that matter for a table where 80% of values are missing?
3. What does `summarize`'s `count` column actually count?

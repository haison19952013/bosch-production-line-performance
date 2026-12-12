# 02 Usual syntax

## Goal

Write the everyday queries for this project in DuckDB's SQL: filtered counts, joins, CTEs, reproducible sampling, CSV reading with explicit types, and reshaping a Bosch-style wide table into long form and back.

## Setup

Create `work/ex02.py`. Generate a parts table with NumPy, then load it into DuckDB:

- 200,000 parts, `Id` 0 to 199,999
- `line`: integer 0 to 3
- `Response`: 1 with probability 0.006, else 0 (store as `int8`)
- `f1`: normal float, about 70% set to `np.nan`

```python
rng = np.random.default_rng(7)
# ... build df ...
con.sql("create table parts as select * from df")
```

Use NumPy for random data. In DuckDB, `setseed(...)` plus `random()` was **not** reproducible on a multi-threaded scan when this guide was checked: two runs with the same seed gave different sums. NumPy with a seeded generator is.

## Tasks

### 1. `range` and `generate_series`

Run both as table functions and as scalar functions, and compare.

```sql
select * from range(3)              -- 0, 1, 2
select * from generate_series(1, 3) -- 1, 2, 3
select range(3), generate_series(1, 3)   -- lists
```

**Check**: you can state which one includes its end value.

### 2. Counts with filters

Per line, compute: number of parts, number of failures, failure rate, and the share of parts where `f1` is present. Use `count(*) filter (where ...)` for failures, not `sum(case ...)`.

```sql
select line, count(*) filter (where Response = 1) as fails
from parts group by all order by all
```

**Check**: overall failure rate is between 0.4% and 0.8%. The share of `f1` present is between 0.28 and 0.32 for every line. Failures summed over lines equal `df["Response"].sum()`.

### 3. A visits table, joins and a CTE

Build a long table of station visits. Each part visits each of 24 stations with a fixed 40% chance, decided by a hash so it is deterministic:

```sql
create table visits as
select Id, s as station from parts, range(24) r(s)
where hash(Id, s) % 10 < 4
```

Then:

- (a) In a CTE, count visits and failures per station. Select from the CTE.
- (b) Find parts with no visits at all, with an anti join.

```sql
select count(*) from parts anti join visits using (Id)
```

**Check**: (a) every station has between 75,000 and 85,000 visits. (b) the count of parts with no visit is close to `200_000 * 0.6**24`, which is about 1. Zero, one or two are all plausible.

<details><summary>Hint</summary>

`using (Id)` joins on equal `Id` and keeps one `Id` column. `group by all` groups by every non-aggregated column in the select list.

</details>

### 4. Reproducible sampling, and rows vs parts

The plan uses "all failures plus 10% of passed parts" for fast iteration. Build it two ways:

- (a) `using sample 10% (bernoulli, 42)` on the passes, `union all` the failures.
- (b) `where Response = 1 or hash(Id) % 10 = 0`.

Run each twice, in two separate processes.

Then sample the **visits** table both ways and compare per part: for how many sampled parts did you get only some of their visits?

**Check**: each method returns the same count on both runs. Both give between 21,000 and 21,500 rows. On the visits table, row sampling with `using sample` leaves nearly every sampled part incomplete. Hashing `Id` leaves zero parts incomplete. Assert the zero.

<details><summary>Hint</summary>

Compare `count(*)` per `Id` in the sample with `count(*)` per `Id` in the full visits table. Join the two and count rows where they differ.

</details>

What does this tell you? Any time features are computed per part from a long table, sample by part, never by row.

### 5. `read_csv` with explicit types

Write a CSV where one column is empty for the first half of the file:

```sql
copy (select i as Id,
        case when i > 50000 and i % 7 = 0 then (i % 100) / 10.0 end as a
      from range(100000) t(i))
to 'exercises/duckdb/work/data/sparse.csv' (header)
```

- (a) `describe select * from read_csv(...)` and note the type of `a`.
- (b) Compute `max(a)`. Is it a number?
- (c) Read again with `types = {'a': 'DOUBLE'}` and recompute.
- (d) Read with `all_varchar = true` and describe again.

**Check**: in (a) `a` is `VARCHAR`; in (b) the max is the string `'9.9'`, not a float; in (c) it is the float `9.9`. Assert the Python type of the result in (b) and (c).

<details><summary>Hint</summary>

The sniffer only looks at a sample of rows. If every sampled value of a column is empty, it cannot know the column is numeric. `max` on strings is alphabetical: `'9.9' > '10.0'`. File 05 has a worse version of this bug.

</details>

### 6. Wide to long with `unpivot`

Build a small Bosch-style wide table with NumPy: 1,000 parts, 12 feature columns named `L{line}_S{station}_F{feature}`, for example `L0_S0_F0, L0_S0_F2, L0_S1_F4, ...` across two lines and six stations, about 80% `NaN`.

- (a) Unpivot it to `(Id, feature, value)`:

  ```sql
  unpivot wide on columns(* exclude (Id)) into name feature value val
  ```

- (b) Add `line` and `station` columns parsed from `feature`. `split_part(feature, '_', 2)` gives `'S1'`; `regexp_extract(feature, 'L(\d+)_S(\d+)', 2)::int` gives `1`.
- (c) Per station, count non-missing values and distinct parts.
- (d) Pivot back to one row per part with one column per station holding the count of non-missing features:

  ```sql
  pivot long on station using count(*) group by Id
  ```

**Check**: (a) the long table has exactly as many rows as there are non-NULL cells in the wide table (compute that in pandas with `notna().sum().sum()`). (c) summing your per-station counts gives the same number. (d) the pivot has fewer than 1,000 rows (about 940 with 80% missing). Explain which parts are gone and why.

<details><summary>Hint</summary>

`unpivot` drops NULLs by default. To keep them, use the other form: `select * from wide unpivot include nulls (val for feature in (...))`. In Python, remember to escape the backslash in `\d` or use a raw string.

</details>

### 7. A list per part

Per part, collect the stations it visited, in station order, as a list, and as a string like `'2>9>15'`.

```sql
select Id, list(station order by station) as path from visits group by Id
string_agg(station::varchar, '>' order by station)
```

**Check**: `len(path)` per part equals that part's row count in `visits`.

### 8. Save results

Write the per-part path table to `work/data/paths.parquet` with `COPY ... TO ... (FORMAT parquet)` and read it back.

**Check**: the round trip keeps the list type (`describe` shows `BIGINT[]` or similar, not `VARCHAR`).

## Explain in plain English

1. Why is sampling rows from a long table a mistake when your model works per part?
2. Why did a numeric column come back as text in task 5, and what is the safe default when you read a CSV whose columns you already know?
3. Why does `unpivot` make "count non-missing per station" an easy group-by?

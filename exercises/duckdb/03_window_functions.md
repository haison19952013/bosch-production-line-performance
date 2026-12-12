# 03 Window functions

## Goal

Compute per-part timing features from a station timestamp table: step order, time between consecutive stations, first and last timestamp, time on the line, and "how busy was the line when this part started". Check every result against pandas.

This is the exact shape of work you will do on the Bosch date table.

## Background in three lines

- An aggregate (`group by`) collapses rows: one output row per group.
- A window function keeps every row and adds a value computed over a set of related rows.
- `partition by` picks the set, `order by` sorts it, and the frame clause picks which rows of the sorted set each row sees.

```sql
select Id, ts,
       ts - lag(ts) over (partition by Id order by ts) as dt_prev
from visits
```

## Setup

Create `work/ex03.py`. Build a long `visits` table directly in DuckDB, deterministic through `hash`:

```sql
create table visits as
with p as (
  select i as Id, (hash(i, 'start') % 170000) / 100.0 as t0 from range(50000) t(i)
),
v as (
  select Id, t0, s as station_idx from p, range(24) r(s) where hash(Id, s) % 10 < 4
)
select Id,
       'L' || (station_idx // 6) || '_S' || station_idx as station,
       station_idx,
       round(t0 + station_idx * 0.5 + (hash(Id, station_idx, 'd') % 100) / 100.0, 2) as ts
from v
```

Each part starts at a time `t0` and moves through its stations in order. Expect about 480,000 rows and close to 50,000 parts. Assert both before you go on.

Then pull the same table into pandas once for checking: `v = con.sql("select * from visits").df()`.

## Tasks

### 1. Ties first

Count pairs of rows with the same `Id` and the same `ts`.

**Check**: the count is greater than zero (about 800 on the checked run).

Why it matters: with ties, `order by ts` alone gives an arbitrary order between the tied rows, so `row_number` and `lag` can differ between runs. Every window in this file must order by `ts, station_idx`. The real Bosch date table has many ties, because several features of one station share a timestamp.

### 2. Step number and time between stations

Per part, add:

- `step`: 1 for the first station visited, 2 for the next, and so on (`row_number`)
- `dt_prev`: time since the previous station (`lag`); NULL on the first step
- `next_station`: the station visited next (`lead`)

Use a named window to avoid repeating yourself:

```sql
select ..., row_number() over w as step
from visits
window w as (partition by Id order by ts, station_idx)
```

Check against pandas: sort by `["Id", "ts", "station_idx"]`, then `groupby("Id").cumcount() + 1` and `groupby("Id")["ts"].diff()`.

**Check**: after merging DuckDB and pandas results on `(Id, station)`, `step` is equal on every row, and `dt_prev` is equal within `np.allclose` once NULL/NaN are filled with the same sentinel. No `dt_prev` is negative.

<details><summary>Hint</summary>

Do not compare row by row without merging. The DuckDB result has no guaranteed order unless you add an `order by` at the end of the query.

</details>

### 3. First, last and time on the line, two ways

- (a) As window columns on every row: `min(ts) over (partition by Id)`, `max(ts) over (partition by Id)`, `count(*) over (partition by Id)`.
- (b) As one row per part with `group by Id`, plus `max(ts) - min(ts)` as `time_on_line`.
- (c) The first and last **station** per part, with `arg_min(station, ts)` and `arg_max(station, ts)`.
- (d) The first row per part using `qualify`:

  ```sql
  select * from visits
  qualify row_number() over (partition by Id order by ts, station_idx) = 1
  ```

**Check**: (a) and (b) agree for every part. `time_on_line` is between 0 and about 12.5. The `qualify` result has one row per part, and its `station` equals `arg_min(station, ts)` from (c) except possibly where the first timestamp is tied.

<details><summary>Hint</summary>

Version (a) keeps 480,000 rows; (b) gives 50,000. You want (b) as a feature table and (a) when you need the part-level value next to each station row, for example "time since this part entered the line".

</details>

### 4. Buckets with `ntile`

On the per-part table from 3(b), split parts into 4 groups by `time_on_line` with `ntile(4) over (order by time_on_line)`. Report count, min and max per group.

**Check**: each group has 12,500 parts (± 1). The groups' ranges do not overlap except at the boundary value.

### 5. Running totals

Bin parts by start time: `floor(first_ts / 100)`. Per bin, compute the number of parts and a running total across bins:

```sql
sum(count(*)) over (order by bin)
```

Do not name the column `day`; it is a keyword and gives a parser error.

**Check**: the last running total equals the number of parts. The running total never decreases.

### 6. Frames: rows vs range

Run this on a tiny table and explain the difference between the two columns:

```sql
select x,
  sum(x) over (order by x rows between unbounded preceding and current row) as by_rows,
  sum(x) over (order by x) as by_default
from (values (1), (2), (2), (3)) t(x)
```

**Check**: `by_default` is 5 for both rows with `x = 2`; `by_rows` gives two different values for them. The default frame with `order by` is a `range` frame, which treats ties as one peer group.

Then compute a 3-row moving average with `rows between 2 preceding and current row` on `range(5)`.

**Check**: the result is `0, 0.5, 1, 2, 3`.

### 7. How busy was the line? A `range` frame over time

On the per-part table, for each part count how many **other** parts started within ±1.0 time units of it:

```sql
count(*) over (order by first_ts range between 1.0 preceding and 1.0 following) - 1
```

Also add the gap to the previous part by start time, with `lag` over `order by first_ts, Id`.

Check against NumPy: sort start times, then use `np.searchsorted` with `side="left"` at `t - 1.0` and `side="right"` at `t + 1.0`.

**Check**: the neighbour counts match NumPy exactly for every part. The mean is around 59 on the checked run (50,000 parts spread over about 1,700 time units, so about 30 per unit, times a 2-unit window).

This is a well-known family of Bosch features: parts that pass through the line close together in time share conditions.

### 8. Wide date table to timing features

The real date table is wide, not long. Rebuild that shape and work back from it.

- (a) Pivot `visits` into one row per part and two date columns per station, named like `L0_S0_D0, L0_S0_D1`, both holding the station's `ts`:

  ```sql
  pivot (select Id, station || '_D' || k as col, ts from visits, range(2) r(k))
  on col using first(ts) group by Id
  ```

- (b) Save it to `work/data/date_wide.parquet`.
- (c) From the Parquet file, unpivot, extract the station with `regexp_extract`, take `min(ts)` per `(Id, station)`, then compute `dt_prev` with `lag` as in task 2.

**Check**: (a) has 50,000 rows and 49 columns. (c) has the same number of rows as `visits`, and its mean `dt_prev` equals your task 2 mean within `1e-9`.

## Explain in plain English

1. What do `partition by`, `order by` and the frame each control in a window function?
2. Why do ties in `ts` make `lag` and `row_number` unreliable, and how did you fix that?
3. When would you choose a window column on every row instead of a `group by` per part?
4. What does the ±1.0 `range` frame in task 7 measure, and why is it a `range` and not a `rows` frame?

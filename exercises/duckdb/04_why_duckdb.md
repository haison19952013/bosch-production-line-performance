# 04 Why DuckDB: experiments

## Goal

Measure, on your own machine, what DuckDB and Parquet buy you on a wide, sparse table, and where they buy nothing. You will end with a small table of timings and memory peaks and a written view of when to use which tool.

Every number below was measured once on a 20-thread Windows laptop with an SSD. Your numbers will differ. The ratios and directions are what matter.

## How to measure

Measure each variant in a **fresh process**. A second read in the same process hits caches and reuses memory, and the peak from an earlier step hides the next one.

Write one script `work/ex04_measure.py` that takes the variant name as an argument, runs only that variant, and prints elapsed time and peak memory. Call it once per variant from the shell or with `subprocess`.

**Time**: `time.perf_counter()` around the work. Take the best of three fresh runs when two variants are close.

**Memory**: use the process's peak resident memory.

```python
import psutil
mi = psutil.Process().memory_info()
mi.peak_wset   # Windows only: peak working set, in bytes
```

On Linux or macOS use `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss` instead (kilobytes on Linux, bytes on macOS). Print the baseline after imports too; it was about 95 MB here.

**Do not trust `tracemalloc` for this.** It only sees allocations made through Python's allocator. Also record `tracemalloc`'s peak in your script, and compare it with the psutil peak in experiment (b). On the checked run, reading the whole Parquet file into pandas showed a `tracemalloc` peak of about 1 MB and a real peak of about 1,650 MB, because Arrow allocates outside Python.

## Experiment (a): wide sparse Parquet vs CSV

**Build** `work/data/wide.parquet`: 300,000 rows, `Id`, 500 `float32` feature columns named `L{l}_S{s}_F{f}`, and an `int8` `Response` (about 0.6% ones). Each feature value is missing with probability 0.8. Values are normal floats rounded to 3 decimals.

Build it in chunks of 50,000 rows so you never hold the whole matrix:

```python
import pyarrow as pa, pyarrow.parquet as pq
with pq.ParquetWriter(path, schema) as w:
    for start in range(0, N, CHUNK):
        ...  # make a NumPy chunk, set 80% to NaN
        w.write_table(pa.Table.from_arrays(arrays, schema=schema))
```

Build each column with `pa.array(col, from_pandas=True)`. Without `from_pandas=True` your missing values are stored as NaN, not NULL. File 05 shows why that breaks every count.

Then write `work/data/wide.csv` from the Parquet file with a DuckDB `COPY`.

**Measure**: file sizes; time to build each; time and peak memory to read the whole file into pandas with `pd.read_csv` and `pd.read_parquet`.

**Expect** (checked run):

| | Size | Read all into pandas | Peak memory |
| --- | --- | --- | --- |
| Parquet | about 115 MB | under 1 s | about 1.6 GB |
| CSV | about 315 MB | 1 to 3 s | about 2.9 GB |

Parquet build took about 8 s, the CSV export about 2 s. The CSV read is the most memory-hungry step in this file. Close other programs first if you have 8 GB of RAM.

**Check**: `count(*)`, `count(L0_S0_F0)` and `sum(Response)` agree between the two files. `count(L0_S0_F0)` is about 20% of rows.

**Reflect**: these values are random, so they compress badly. Why does Parquet still win on size? (Think about how 80% empty cells are stored in each format.) Why would real sensor data, with many repeated values, widen the gap?

## Experiment (b): column pruning

**Measure** reading `Id`, `L0_S0_F0`, `Response` (3 of 502 columns), each variant in a fresh process:

1. `pd.read_parquet(path)` then select the 3 columns
2. `pd.read_parquet(path, columns=[...])`
3. `con.sql("select Id, L0_S0_F0, Response from '...parquet'").df()`
4. `pd.read_csv(path, usecols=[...])`
5. the same 3 columns from `read_csv(...)` in DuckDB

**Expect** (checked run): variants 2 and 3 took 0.04 to 0.06 s with a peak of 120 to 140 MB, that is, almost nothing above the baseline. Variant 1 took about 0.7 s and peaked at about 1.65 GB. CSV variants took 0.6 to 2 s: a CSV row must be scanned in full to find the third column, whatever tool you use. On the checked run DuckDB was *slower* than pandas on the CSV (about 2 s vs 0.6 s).

**Check**: all variants return a 300,000 x 3 table with identical `L0_S0_F0` NULL counts.

**Reflect**: variant 2 is as fast as DuckDB. So is column pruning a DuckDB feature or a Parquet feature? What does DuckDB add on top, once you need more than "read these columns"?

## Experiment (c): a group-by and a window over more rows than you want in pandas

**Build** `work/data/long.parquet` directly with DuckDB: from `range(40000000)`, keep about 70% of rows with a hash filter, columns `Id = i // 12`, `station = i % 12`, `ts` as a `float` from a hash. Expect about 28 million rows, about 3.3 million parts, and a file of about 150 MB. It took about 2 s.

**Measure**, each in a fresh process, writing results to Parquet with `COPY` so nothing large comes back to Python:

1. DuckDB: per-part `min(ts)`, `max(ts)`, `count(*)`
2. pandas: `read_parquet` then the same `groupby`
3. DuckDB: `ts - lag(ts) over (partition by Id order by ts, station)` for every row
4. pandas: sort by `Id, ts, station`, then `groupby("Id")["ts"].diff()`
5. variant 3 again after `set memory_limit = '500MB'`
6. variant 3 again with `set memory_limit = '200MB'`
7. variant 6 plus `set preserve_insertion_order = false` and `set threads = 4`

Before variants 5 to 7, also run `set temp_directory = 'exercises/duckdb/work/data/spill'`. Otherwise DuckDB spills into `.tmp/` at the repo root, which git does not ignore.

**Expect** (checked run):

| Variant | Time | Peak memory |
| --- | --- | --- |
| 1 DuckDB group-by | about 0.2 s | about 350 MB |
| 2 pandas group-by (incl. read) | about 1.2 s | about 1.65 GB |
| 3 DuckDB window | about 1.4 s | about 1.1 GB |
| 4 pandas window (incl. read) | about 12 s | about 2.5 GB |
| 5 DuckDB window, 500 MB limit | about 1.9 s | about 700 MB |
| 6 DuckDB window, 200 MB limit | fails | `OutOfMemoryException` |
| 7 with the three settings | about 3 s | about 300 MB |

**Check**: variants 3 and 4 give the same row count and the same mean `dt` to a relative tolerance of `1e-6`. Exact equality fails because pandas sums `float32` differently; on the checked run the means were 105.487350 and 105.487354. In variant 7, list the spill folder from a background thread while the query runs, or call `duckdb_temporary_files()`, and confirm files appear there.

**Reflect**:

- Variant 5 peaked above its 500 MB limit. What is `memory_limit` actually limiting?
- Read the variant 6 error message in full. It lists the fixes you used in variant 7. Why does keeping insertion order cost memory?
- The Bosch numeric table is about 1.18 million rows by 970 columns. Which of these variants does it most resemble when you unpivot the date table?

## Experiment (d): same query, data already in pandas

Load `long.parquet` into a DataFrame once, then time (best of 3, same process this time) the per-part min/max/count:

1. `df.groupby("Id")["ts"].agg(["min", "max", "count"])`
2. `con.sql("select Id, min(ts), max(ts), count(*) from df group by Id").df()`

Then repeat task 2 of file 03 (step, `dt_prev` on 480,000 visit rows) in both tools.

**Expect** (checked run): on 28 million rows DuckDB was about 3x faster (0.17 s vs 0.58 s), including the conversion back to a DataFrame. On the 480,000-row visits table there was no gain: pandas took about 0.13 s, DuckDB about 0.19 s.

**Reflect**: why does the gap grow with size? What fixed costs does DuckDB pay per query?

## Experiment (e): honest limits

Measure these three and write one sentence on each.

1. **Tiny data.** Group 100 rows by `Id`, best of 50 runs. Checked run: pandas about 0.15 ms, DuckDB about 1.5 ms. Ten times slower, and irrelevant unless it runs in a loop.
2. **Feeding a model.** LightGBM and scikit-learn need an in-memory matrix. Fetch all 500 features of `wide.parquet` as a `float32` NumPy array with `.df().to_numpy(dtype=np.float32)`. Checked run: about 1.8 s and 600 MB for the array itself. DuckDB cannot avoid that cost; it can only make sure you fetch the rows and columns you need. Also try `.fetchnumpy()` on a nullable column and look at the type you get back (it is a `numpy.ma.MaskedArray`, not a plain array with NaN).
3. **Row-wise logic.** Pick a rule that is easy in Python and awkward in SQL (for example "the longest run of consecutive stations without a gap above 2.0"). Write it in pandas or NumPy. Do not force it into SQL.

**Reflect**: complete the sentence: "I use DuckDB when ..., and pandas or NumPy when ...".

## Results table

Fill this in and keep it in your notes.

| Experiment | Variant | Time (s) | Peak (MB) | File size (MB) |
| --- | --- | --- | --- | --- |
| a | ... | | | |

## Explain in plain English

1. Why is a 500-column, 80%-empty table smaller and faster as Parquet than as CSV?
2. Where did DuckDB's advantage come from in these experiments: speed, memory, or both? Point to your numbers.
3. What does `memory_limit` limit, and what happens when a query needs more?
4. Name two situations from this project where you will *not* use DuckDB.

# DuckDB exercises

A hands-on guide to DuckDB for this project. You build everything yourself on synthetic data generated on your machine. Nothing here downloads data.

The guide gives you tasks, hints, short syntax examples and checks. It does not give full solutions. If you get stuck, open the hints first, then the DuckDB docs.

## Why this exists

The Bosch tables are 1.18 million rows by about 970 mostly-empty columns. You will use DuckDB to:

- convert and query wide Parquet files without loading them whole into pandas;
- compute per-part features from the date table with window functions (first and last timestamp, time between stations, time on the line);
- do this with checks, so a wrong query does not silently produce wrong features.

## Setup

All commands run from the repo root.

1. Check the environment:

   ```
   uv run python -c "import duckdb, pandas, pyarrow, numpy; print(duckdb.__version__, pandas.__version__, pyarrow.__version__, numpy.__version__)"
   ```

   This guide was checked with duckdb 2.0.1, pandas 3.1.2, pyarrow 26.0.1, numpy 2.5.5 on Python 3.12, Windows 11.

2. Check that `psutil` imports (used in file 04 to measure memory):

   ```
   uv run python -c "import psutil; print(psutil.__version__)"
   ```

   In this repo `psutil` is present only because `ipython` (a dev dependency) pulls it in. It is not a direct dependency. If the import fails, run `uv sync` to install the dev group. Do not add it to the project just for these exercises.

3. Create your working folders:

   ```
   mkdir -p exercises/duckdb/work/data
   ```

   - Your scripts go in `exercises/duckdb/work/`, one per exercise file, e.g. `work/ex01.py`.
   - Run them with `uv run python exercises/duckdb/work/ex01.py`.
   - Every generated file (CSV, Parquet, `.duckdb` database, spill files) goes under `exercises/duckdb/work/data/`.

4. Know what git ignores. The repo `.gitignore` already contains `data/` and `*.parquet`. So anything under `work/data/` is ignored, and so is any Parquet file anywhere. Your `.py` files in `work/` are not ignored; they will show up in `git status`. Decide yourself whether to commit them.

   One trap: when DuckDB spills to disk, it uses a `.tmp/` folder in the current directory by default. That is the repo root, and `.tmp/` is not ignored. File 04 shows you how to point spilling at `work/data/` instead.

5. Windows console. Printing a DuckDB relation draws a box with Unicode characters. On a cp1252 console this fails with `UnicodeEncodeError`. Either set `PYTHONUTF8=1` in your shell, or convert to pandas first (`print(rel.df())`).

## Order and time

| File | Topic | Time |
| --- | --- | --- |
| [01_first_steps.md](01_first_steps.md) | Connections, results, pandas, CSV and Parquet, `describe`, `summarize` | 45 min |
| [02_usual_syntax.md](02_usual_syntax.md) | Group by, filters, joins, CTEs, sampling, `read_csv` options, pivot and unpivot | 1.5 h |
| [03_window_functions.md](03_window_functions.md) | `row_number`, `lag`, `lead`, partitions, frames, a station timing table checked against pandas | 2 h |
| [04_why_duckdb.md](04_why_duckdb.md) | Experiments: Parquet vs CSV, column pruning, memory, larger-than-comfortable group-by, honest limits | 2 h |
| [05_wide_table_pitfalls.md](05_wide_table_pitfalls.md) | Bugs that hit this project, each reproduced and fixed | 1 h |

Do them in order. File 05 can be read early, but the exercises assume files 01 to 02.

## How each file works

- **Goal**: what you can do at the end.
- **Setup**: the data to generate.
- **Tasks**: numbered. Write one script per file, or one per task if you prefer.
- **Hints**: collapsed. Try first.
- **Check**: a condition your answer must satisfy. Write it as an `assert` in your script, not as a number you eyeball.
- **Explain in plain English**: answer in two to five sentences, in a comment at the bottom of your script or in your notes. If you cannot, redo the task.

## Two API rules for DuckDB 2.x

Older tutorials will mislead you here. Both were checked on duckdb 2.0.1.

- `con.sql(...)` returns a *relation*. A relation has `.fetchall()`, `.df()`, `.fetchnumpy()`, but **no** `.fetchone()`. Calling it raises `AttributeError` with a message telling you to use `rel.limit(1).fetchall()`.
- `con.execute(...)` returns the connection with a pending result. If you do not read that result to the end (for example you call `.fetchone()` once), the next `con.sql(...)` raises `ResourceInUseException`. Use `con.execute(...).fetchall()`.

## What you will be able to explain afterwards

- The difference between a relation (a lazy query) and a result, and when the query actually runs.
- Why Parquet is smaller and faster than CSV for a wide, mostly-empty table, and what "column pruning" means.
- Why `tracemalloc` cannot measure DuckDB or Arrow memory, and what to measure instead.
- How DuckDB handles a query whose data does not fit comfortably in memory (streaming, `memory_limit`, spilling), and what that costs.
- How `partition by`, `order by` and the frame clause decide what a window function sees.
- How to compute first and last timestamp, time between stations and time on the line per part, and how to check it against pandas.
- How to take a reproducible sample, and why sampling rows is not the same as sampling parts.
- Why CSV type auto-detection can silently corrupt a mostly-empty column, and how to prevent it.
- The difference between NULL and NaN, and why it matters for "missing" counts.
- When pandas or NumPy is the better tool.

# Progress

Plan: [docs/plan.md](docs/plan.md). Plan start 2026-12-10 (week 1; restarted from 2026-10-26, all weeks shifted by 45 days, week 24 starts 2027-05-20). Update the sheet for hours and ratings; use this file for what was done and why.

## Status

| Week | Status | Notes |
|---|---|---|
| 1 | In progress | Project scaffolding done (uv, CLAUDE.md). Next: CSV to Parquet with DuckDB, profiling. |

## Log

### 2026-12-10
- Created uv project (Python 3.12) and Claude project files.
- Converted `train_numeric.csv` (2.1 GB) to Parquet (219 MB) with `scripts/convert_to_parquet.py`.
- Profiled it (`scripts/profile_numeric.py`, report in [docs/profile_numeric.md](docs/profile_numeric.md)): 1,183,747 parts, 6,879 failures (0.581%), 968 numeric features, 18.92% of cells non-null.
- Wrote [docs/data_description.md](docs/data_description.md) from the arXiv paper and NYC blog (the Kaggle page is not fetchable), checked against the CSV headers. Found two source errors: the blog's "5% numeric populated" (real: 18.92%) and the paper's train row count.
- Added the official Kaggle description text (pasted by the user) to the data description as source `[K]`.
- Gotcha: a single DuckDB query summing 968 null checks crashes silently; count per-part non-nulls in pyarrow batches.

## Decisions

Format: date, decision, reason, outcome.

- 2026-12-10: Python 3.12 pinned. Reason: Python 3.14 lacks reliable wheels for xgboost, lightgbm and shap.

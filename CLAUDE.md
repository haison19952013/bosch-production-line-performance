# Bosch production line failure prediction

Project 1 of a 24-week ML plan ([docs/plan.md](docs/plan.md), weeks 1 to 8). The plan is a static copy of a Google Sheet; status lives in the sheet, not here. Read the matching week in the plan before starting work on it.

## Goal

Predict which parts fail the final quality check (`Response = 1`, about 0.58%) from line, station and timing data, and find which stations matter. The aim is defensible rigor on validation, not leaderboard score.

## Environment

- uv project, Python 3.12 (pinned; 3.14 lacks reliable wheels for the ML stack).
- Run everything through uv: `uv run pytest`, `uv run ruff check .`, `uv run jupyter lab`.
- Add dependencies with `uv add` (`--dev` for tooling). Poor network: avoid large downloads.

## Data

- Raw Kaggle CSVs are in `data/`. Each is a folder named like the file, so the path is `data/train_numeric.csv/train_numeric.csv`.
- Each training table is about 2.8 GB and mostly empty. Never load a whole CSV into pandas. Use DuckDB to convert to Parquet once (keep `Id` and `Response`), then work from Parquet in `data/parquet/`.
- Skip the categorical file unless everything else is finished.
- `data/` is git-ignored. Do not commit data or large artifacts.
- Feature names are `L{line}_S{station}_F{feature}` (numeric) and `_D` (date). Group by line and station.

## Rules that matter (from the plan)

- Split by time, never randomly, for any reported score. Evaluate on the unsampled holdout; the 10% sample of passed parts is only for fast iteration.
- Choose columns, thresholds and any fitted preprocessing inside the training split only. Threshold is chosen on validation and reported on test.
- Metrics: PR-AUC, MCC at the chosen threshold, recall at a fixed alert rate, expected cost, calibration, bootstrap intervals. Never headline accuracy or ROC-AUC. Always state prevalence.
- Features are anonymized. Do not claim physical causes.
- Log progress per week in `PROGRESS.md`, including every sampling, feature-family and modeling decision with its reason.

## Layout

- `src/`: reusable code (feature pipeline, splits, metrics), installed into the venv so notebooks and scripts import it as `from src.<module> import ...`. One command should rebuild the feature table from Parquet.
- `scripts/`: one-time scripts (e.g. `convert_to_parquet.py`). Run as `uv run python scripts/<name>.py`. Move anything reused into `src/`.
- `exercises/`: hands-on learning guides (markdown only, no solutions) by topic: `duckdb/`, `metrics/`, `xgboost/`. The learner's own code goes in `exercises/<topic>/work/`. See `exercises/README.md` for how to write a new one; every snippet and number in a guide must have been run by its author.
- `notebooks/`: profiling and experiments. Keep logic in `src/` and import it.
- `tests/`: pytest, including leakage guards and metric tests, small fixtures only.
- `docs/`: plan and write-ups. `plan.md` and deliverables (metric rationale, later validation report, model card, case study) at the top; `data/` (description, dictionary, profile, leakage risks, selected columns); `results/` (reports and figures written by scripts, do not edit by hand); `reviews/` (weekly self-review sheets). Directory constants are in `src/my_dirs.py` (`DOCS_DATA`, `RESULTS`, `REVIEWS`). See `docs/README.md`.

## Git workflow

- One branch per task (e.g. `feat/profile-numeric`). When the task is done, merge into `main` with `git merge --no-ff`, then delete the branch.
- Commit and push only when asked.

## Conventions

- ruff for lint and format; keep tests fast (under a minute).
- Set random seeds explicitly and repeat noisy experiments over three seeds.

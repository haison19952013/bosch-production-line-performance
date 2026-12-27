# Bosch production line failure prediction

Project 1 of a 24-week ML plan ([docs/plan.md](docs/plan.md), weeks 1 to 8). The plan is a static copy of a Google Sheet; status lives in the sheet, not here. Read the matching week in the plan before starting work on it. From week 6 the work follows [docs/roadmap.md](docs/roadmap.md) (revised 2026-12-20); it wins where it differs from the older text.

## Goal

Predict which parts fail the final quality check (`Response = 1`, about 0.58%) from line, station and timing data, and find which stations matter. Two targets since 2026-12-20: (1) the best model we can build honestly, and (2) an end-to-end product around it with MLOps components, to build ML engineering skills. Defensible rigor on validation comes first; a leaderboard-style score built on leakage does not count.

## Environment

- uv project, Python 3.12 (pinned; 3.14 lacks reliable wheels for the ML stack).
- Run our own files by path: `uv run python src/train.py`, never `python -m src.train`. No CLI package for now (user's choice, 2026-12-25).
- Run everything through uv: `uv run pytest`, `uv run ruff check .`, `uv run jupyter lab`.
- Add dependencies with `uv add` (`--dev` for tooling). Poor network: avoid large downloads.

## Data

- Raw Kaggle CSVs are in `data/`. Each is a folder named like the file, so the path is `data/train_numeric.csv/train_numeric.csv`.
- Each training table is about 2.8 GB and mostly empty. Never load a whole CSV into pandas. Use DuckDB to convert to Parquet once (keep `Id` and `Response`), then work from Parquet in `data/parquet/`.
- The categorical file is in use (since 2026-12-20): 18 of its 2,140 columns take more than one value and one of them adds signal. Convert it once with DuckDB or pyarrow batches (about 90 s, 53 MB of Parquet), keep `Id`, and fit value codes on the training split only.
- `data/` is git-ignored. Do not commit data or large artifacts.
- Feature names are `L{line}_S{station}_F{feature}` (numeric) and `_D` (date). Group by line and station.

## Rules that matter (from the plan)

- Split by time, never randomly, for any reported score. Evaluate on the unsampled holdout; the 10% sample of passed parts is only for fast iteration.
- Choose columns, thresholds and any fitted preprocessing inside the training split only. Threshold is chosen on validation and reported on test.
- Metrics: PR-AUC, MCC at the chosen threshold, recall at a fixed alert rate, expected cost, calibration, bootstrap intervals. Never headline accuracy or ROC-AUC. Always state prevalence.
- Never use `Id`, the `Id` gap to a neighbouring part, or any copy-of-record feature in the working model (leakage risk 11 in `docs/data/leakage_risks.md`). Such features may only appear in a benchmark labelled `dataset_conditional`.
- The test split has been viewed in earlier reports (weeks 2 to 4, cited in week 3 decisions). Nothing chosen after 2026-12-20 may use it; selection runs on rolling time-ordered folds inside train and valid, and the final number comes from one locked run of a pre-registered pipeline (see the roadmap, section 3). That run was made on 2026-12-27 (`docs/results/final_test.md`); never repeat it, and label any later score on that period "period already seen".
- Features are anonymized. Do not claim physical causes.
- Every week has a self-review sheet `docs/reviews/week<N>_review.md` (weeks 8b to 8d: `week8b_review.md` and so on), with the same nine sections as the earlier ones and linked in `docs/README.md`. Write it when the project part of the week is done, say what is still open, and update it when the week closes.
- Log progress per week in `PROGRESS.md`, including every sampling, feature-family and modeling decision with its reason.

## Layout

- `config.json`: all settings of the XGBoost model (training, XGBoost, alert rule). Only `src/config.py` reads it and explains each setting; code imports `CONFIG`, `COST_FP`, `COST_FN` from there.
- `src/`: reusable code, installed into the venv (editable) so notebooks and scripts import it as `from src.<group>.<module> import ...`. Imports point one way, checked by `tests/test_layout.py`: basics <- `features` <- `model` <- commands; `research` may use all of these except commands, and only `scripts/` and `tests/` may use `research`. Do not name a folder `data` or `models` (git-ignored), or a file in `src/` like a standard Python module.
  - Commands, run by path: `build.py` (rebuilds the data and feature files from Parquet: `uv run python src/build.py`, `--list`, `--only a,b`, `--force`, `--from-csv` to start from the raw CSVs), `train.py` (trains the XGBoost model and saves it in `models/`, git-ignored), `registry.py` (which saved model is in use: `list`, `log`, `promote`, `rollback`; the next three use that model unless `--model` is given), `score.py` (scores Parquet files of raw parts with a saved model), `monitor.py` (checks a batch against the training period, and the model against known results), `api.py` (web service for single parts, this computer only), `runs.py` (opens the MLflow list of runs, `mlruns.db`, git-ignored; `train.py` and `scripts/experiments/fold_run.py` add to it), `manifest.py` (checksums of the data files; after rebuilding a data file run it with `--write`), `synthetic.py` (made-up parts shaped like the Bosch files; the variable `BOSCH_DATA` points every command to such a folder).
  - Basics: `config.py`, `my_dirs.py` (folders), `splits.py` (time split, rolling folds, test guard), `metrics.py`.
  - `features/`: `stations.py` (column names to stations), `featurize.py` (`build_features`: raw parts to the columns of the XGBoost model, the one path for training, scoring and the API; `FeatureSpec`), `parts.py` (reads and checks files of raw parts for scoring), `tables.py` (reads the saved Parquet tables, sampling rule, categorical levels).
  - `model/`: `working_model.py` (`fit`, training data), `calibration.py`, `operating_point.py` (alert rules, shift to the recent failure rate, label delay), `bundle.py` (save and load a trained model as one folder), `registry.py` (`models/registry.json` and the checks before a promotion), `tracking.py` (`log_run`; switches off MLflow's reporting), `explain.py` (SHAP per station, top stations of a part), `monitoring.py` (the checks behind `monitor.py` and the reference saved with each model).
  - `research/` (shared by experiments, never used by the product): `fold_data.py`, `fold_models.py` (fold scores and `fold_metrics` of the XGBoost model, the week 7 settings, `WORKERS`), `bootstrap.py`, `reporting.py`, `importance.py`, `tuning.py` (`BayesSearchCV` on given folds), `smote.py`, `route_encoding.py`, `extra_features.py` (timing and path features, not in the XGBoost model), `recent.py` (distance to the recent normal value, not in the XGBoost model), `forest_features.py` (Isolation Forest scores, not in the XGBoost model), `significant.py` (hard passes in rounds, lighter noisy failures, not in the XGBoost model), `version_test.py` (tests a new version of the XGBoost model: choose inside the training parts, then one test on the four blocks), `neighbours.py` (Id-neighbour benchmark and repeat records, never features of the XGBoost model), `kaggle.py` (features of the Kaggle parts, checked submission files), `replay.py` (retraining policies over past batches), `context.py` (columns and labelled examples for the NVIDIA model), `comparison.py` (table and paired differences of several models on the folds), `final_run.py` (batches, known results, lock and intervals of the final test).
- `scripts/`: one-time scripts grouped by stage, each runnable alone as `uv run python scripts/<stage>/<name>.py`: `data/` (CSV to Parquet, timestamps, split, sample, profile, dictionary), `features/` (station counts, column selection, station and timing features), `experiments/` (models and analyses that write `docs/results/`; `kumo_score.py` runs in its own environment on the graphics card: `uv run --script`). Keep scripts thin: code used by two scripts, or worth a test, moves into `src/` with a test. `make_blog_figures.py` (personal) stays at the top level.
- `exercises/`: hands-on learning guides (markdown only, no solutions) by topic: `duckdb/`, `metrics/`, `xgboost/`, `leakage/`. The learner's own code goes in `exercises/<topic>/work/`. See `exercises/README.md` for how to write a new one; every snippet and number in a guide must have been run by its author.
- `notebooks/`: profiling and experiments. Keep logic in `src/` and import it.
- `tests/`: pytest, including leakage guards and metric tests, small fixtures only. `test_end_to_end.py` runs build, train, score and the service on made-up data; `test_repository.py` fails when a data, model or token file is tracked.
- `.github/workflows/ci.yml`: lint, format and all tests on every push (about a minute). It never sees the real data; a test that needs it must skip itself.
- `docs/`: plan and write-ups. `plan.md` and deliverables (metric rationale, later validation report, model card, case study) at the top; `data/` (description, dictionary, profile, leakage risks, selected columns); `results/` (reports and figures written by scripts, do not edit by hand); `reviews/` (weekly self-review sheets). Directory constants are in `src/my_dirs.py` (`DOCS_DATA`, `RESULTS`, `REVIEWS`). See `docs/README.md`.

## Git workflow

- One branch per task (e.g. `feat/profile-numeric`). When the task is done, merge into `main` with `git merge --no-ff`, then delete the branch.
- Commit and push only when asked.

## Conventions

- ruff for lint and format; keep tests fast (under a minute).
- Training and other heavy runs stay under 50% of the CPU (10 of 20 threads) and 50% of the memory (16 of 32 GB), all processes together: at most `WORKERS` = 2 folds at once with 5 threads each. Run heavy scripts one after another.
- Set random seeds explicitly and repeat noisy experiments over three seeds.

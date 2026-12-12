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
- Built the working dataset `data/parquet/train_numeric_sample10.parquet` (`scripts/make_sample.py`): 124,213 rows = all 6,879 failures + 117,334 passes (9.97% of passes), failure rate 5.54%. The full `train_numeric.parquet` is the untouched evaluation copy.
- Wrote the leakage-risk list [docs/leakage_risks.md](docs/leakage_risks.md): 10 risks, each with where it bites here, a guard and a status. Risks 4 (`Id` order) and 6 (path features that exist because of failure) need the date file to verify.
- Built the data dictionary (`scripts/build_data_dictionary.py`): [docs/data_dictionary.md](docs/data_dictionary.md) by line and station and [docs/data_dictionary.csv](docs/data_dictionary.csv), one row per feature (4,264 features, 52 stations). Counts match the paper. The `D(n)`/`F(n-1)` pairing holds for 1,124 of 1,156 date columns, not all. Statistics are label-free on purpose (leakage risk 1).
- Converted `train_date.csv` to Parquet (837 MB). `scripts/check_date.py` writes `data/parquet/train_date_summary.parquet` (per part: first and last timestamp, timestamp count) and checks: `Id` is not in production order (Spearman 0.002), so risk 4 is guarded and splits must use timestamps; 582 parts (0.05%) have no numeric measurement and no timestamp at all; median time on the line is 3.70 units.
- Completed the data dictionary with exact fill rates for all 4,264 features (numeric 18.9%, categorical 2.7%, date 17.8%). Categorical fill is counted straight from the CSV, without converting that file. `summarize` rounds null percentage to 0.01%, so the script uses exact counts instead. Paired numeric and date columns have identical fill rates (366 of 366).
- Added section 10 "Optional investigations" to `docs/plan.md`: a time-boxed (3 h) look at NVIDIA Kumo Tabular as a Bosch candidate or baseline, after week 8. Not in the sheet yet.
- Week 2: added `src/metrics.py` (thin helpers over sklearn: best threshold by MCC or cost, cost, recall and precision at an alert rate) and `src/splits.py` + `scripts/make_split.py` (time-ordered split, `data/parquet/split.parquet`). Tests in `tests/` (13 pass).
- Split result: train 709,906 parts / 5,185 failures (0.730%), valid 236,643 / 728 (0.308%), test 236,616 / 964 (0.407%), excluded 582 / 2. **The failure rate is not stable over time**: in 20 equal-size time bins it ranges from 0.23% to 1.04%, with no monotone trend. So PR-AUC and precision are not comparable across splits (prevalence differs), and a threshold tuned on valid meets a different base rate on test. Report prevalence next to every metric; check calibration and recall at an alert rate, which depend less on the base rate.
- Built per-part, per-station counts of non-null numeric measurements (`scripts/make_station_counts.py` -> `data/parquet/station_counts.parquet`, 50 stations + total; mean total 183.1, matches the profile). Label-free, so no leakage by itself.
- Week 2 baselines (`scripts/baselines.py` -> [docs/baselines.md](docs/baselines.md)): majority, logistic regression on 50 per-station counts + total, default XGBoost on 968 numeric features. Trained on the 10% sample's train-split part (75,325 parts, 5,185 failures); scored on the full unsampled valid (0.308% failures) and test (0.407%) splits; thresholds chosen on valid, reported on test. Test results: PR-AUC logistic 0.0166, xgboost 0.0120, majority 0.0041 (prevalence); MCC at the valid-chosen threshold logistic 0.079, xgboost 0.063; recall at 1% alerts logistic 11.6%, xgboost 10.1%. Cost (Scania 10 and 500, an assumption): logistic 90.9% and xgboost 94.5% of the cost of flagging nothing. Every score falls from valid to test. One run, no intervals; the logistic's edge over default XGBoost on test is within what noise on 964 failures could produce, so make no claim from it yet.
- Prevalence experiment (`scripts/prevalence_experiment.py` -> [docs/prevalence_experiment.md](docs/prevalence_experiment.md), figure in `docs/figures/`): synthetic data with the same signal at 50%, 20%, 5%, 2% and 0.6% prevalence, same logistic regression, 3 seeds. ROC-AUC stays at 0.868 throughout. PR-AUC falls 0.867 -> 0.092 and MCC 0.57 -> 0.15. At 0.6% prevalence accuracy at the MCC-best threshold is 0.991, below the 0.994 of predicting all passes. Chart palette validated with the dataviz script (3 slots, all-pairs pass; contrast warning handled by direct labels and the table).
- Wrote the metric rationale [docs/metric_rationale.md](docs/metric_rationale.md): PR-AUC, MCC at a valid-chosen threshold, recall at an alert rate and expected cost as headline metrics, with prevalence, confusion matrix, calibration (week 4) and bootstrap intervals (week 8) alongside; why not accuracy or ROC-AUC, with the experiment and baseline numbers; limits.
- Added `exercises/` (2026-12-12): learning guides for DuckDB (5 files), metrics from scratch (6 files) and XGBoost from scratch in NumPy (6 files), each with a README, plus `exercises/README.md` on how to create new ones. Drafted by three Opus agents that ran every snippet in a scratch folder; spot-checked by hand (metrics ROC/AP numbers, DuckDB crash threshold and `summarize` rounding, XGBoost stump values and the no-1/2 gain). Findings worth keeping: XGBoost's `gain` has no factor 1/2 and prunes with `gamma` after growing; DuckDB 2.0 crashes silently on a single expression with about 900 terms; CSV auto-typing can silently round values; NaN written to Parquet is not NULL.
- Decision 2026-12-11: costs for the cost-based threshold are Scania's 10 per false alarm and 500 per missed failure (ratio 1:50), chosen by the user, because Bosch publishes no costs.
- Gotcha: a single DuckDB query summing 968 null checks crashes silently; count per-part non-nulls in pyarrow batches.

## Decisions

Format: date, decision, reason, outcome.

- 2026-12-10: Sampling rule: keep every failed part, keep a passed part if `hash(Id + 20261210) % 100 < 10`. Reason: fast iteration; hashing on Id is reproducible and independent of row order. Limits: the sample has 5.54% failures, so probabilities are inflated and metrics on it are not valid; only the training side of a time-ordered split may be drawn from it, and all reported scores come from the full unsampled holdout.
- 2026-12-11: Split rule: order parts by first timestamp (`t_min`, from the date file); earliest 60% train, next 20% valid, last 20% test; boundaries are quantiles of `t_min`, ties stay on the earlier side. Parts with no timestamp (582) are excluded because they cannot be placed in time. Reason: `Id` is not in production order, and a later holdout matches how the model would be used. No purge gap yet: parts last a median 3.70 units, so a few parts near a boundary overlap in time; test the effect in week 6. All models are scored on the same valid and test sets.
- 2026-12-10: Python 3.12 pinned. Reason: Python 3.14 lacks reliable wheels for xgboost, lightgbm and shap.

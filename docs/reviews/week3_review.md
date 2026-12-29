# Week 3 review

Use this to check week 3 yourself: what exists, what the numbers are, what you should be able to explain without notes, and what is still open. Plan reference: week 3 in [plan.md](../plan.md). The project part is done; the practice, the hyperparameter explainer and the interview answer are yours.

## 1. The "done when" check

The plan says: without notes, explain what eight XGBoost hyperparameters do and show a plot from your own runs for at least four of them. **Not done yet.** It needs the practice runs (section 2) and your explainer.

## 2. Deliverables

| Plan deliverable | Where | Check |
|---|---|---|
| Counts and per-station summaries, columns chosen on train only | [selected_columns.csv](../data/selected_columns.csv) from [select_columns.py](../../scripts/features/select_columns.py); [make_station_features.py](../../scripts/features/make_station_features.py) | 702 of 968 columns kept; no label used |
| Baseline rerun, what changed | [week3_station_features.md](../results/week3_station_features.md), [week3_date_features.md](../results/week3_date_features.md) | Same holdout as week 2 |
| Experiment notebook with plots | A script and reports instead of a notebook, by choice. No plots yet for hyperparameters. | Yours: practice runs |
| First feature table | `data/parquet/station_features.parquet`, `station_features_z.parquet`, `date_features.parquet` (git-ignored) | Rebuild commands in section 8 |
| One-page hyperparameter explainer | **Not done. Yours to do.** | Section 5 |
| Interview answer: why XGBoost over a neural network | **Not done. Yours to do.** | Section 5 |

Beyond the plan: [route_analysis.md](../results/route_analysis.md) and [route_flag_check.md](../results/route_flag_check.md) (the main finding), [src/research/reporting.py](../../src/research/reporting.py) (shared holdout table).

## 3. Key numbers

Feature sets tried (all label-free, built from numeric and date files):

| Set | Columns | What it describes |
|---|---|---|
| route counts | 51 | how many measurements per station (+ total) |
| raw summaries | 147 | mean, min, max of raw values per station (mixes units) |
| z summaries | 196 | mean, min, max of train z-scores per station, plus a count of values with absolute z above 3 |
| timing | 105 | part duration, per station offset from the part's first timestamp and dwell; no absolute time |

Test results, same 236,616 unsampled parts (prevalence 0.407%), thresholds from valid:

| Model | PR-AUC test | MCC | Recall at 1% alerts | Cost vs flagging nothing |
|---|---|---|---|---|
| logistic, counts (week 2) | 0.0166 | 0.079 | 11.6% | 90.9% |
| xgboost, 968 raw (week 2) | 0.0120 | 0.063 | 10.1% | 94.5% |
| logistic, counts + raw summaries | 0.0087 | 0.057 | 5.3% | 96.4% |
| xgboost, counts + raw summaries | 0.0150 | 0.067 | 11.3% | 93.3% |
| logistic, counts + z summaries | 0.0092 | 0.041 | 5.6% | 97.3% |
| xgboost, counts + z summaries | 0.0135 | 0.066 | 10.1% | 100.0% |
| logistic, counts + timing | 0.0162 | 0.085 | 11.9% | 92.4% |
| xgboost, counts + timing | 0.0161 | 0.068 | 10.8% | 92.4% |

The route (train split first, then checked on valid; test not used):

| Route | Train parts | Train failure rate | Valid parts | Valid failure rate |
|---|---|---|---|---|
| visits `L3_S32`, no `L3_S33` (flagged) | 4,264 | 17.99% | 1,064 | 13.16% |
| everything else | 705,642 | 0.63% | 235,579 | 0.25% |

- The flagged route holds 14.8% of train failures and 19.2% of valid failures.
- Valid PR-AUC: random 0.0031, flag alone 0.0278, logistic on counts 0.0401, XGBoost on counts + timing 0.0328.
- Outside the flagged route the models on counts and timing score 0.0027 to 0.0028 on valid, against a prevalence of 0.0025: random. XGBoost on the 968 raw columns scores 0.0076, about 3 times random: weak, but not nothing.
- XGBoost gain share: `cnt_L3_S33` 60%, `off_L3_S32` 8%, nothing else above 2%.

## 4. Be able to explain, without notes

1. **What did we find, in one sentence?** One route, visiting `L3_S32` but not `L3_S33`, fails at 18% on train and 13% on valid (the rest: 0.63% and 0.25%) and covers only 15% to 19% of failures. The models on counts, summaries and timing learned little else; only the raw columns showed a weak extra signal.
2. **Why is prevalence still low if one group fails at 18%?** That group is 0.6% of parts. The overall rate is a blend of a tiny high-risk group and a huge low-risk one.
3. **What does "visit" mean here?** At least one non-empty measurement at the station. We cannot see a part that passed a station without being measured.
4. **Why were the raw per-station mean, min and max a poor idea?** Columns have different units, so the max is dominated by the largest-scale column. Z-scoring each column with train statistics fixes the scale, but did not help.
5. **Why are the standard deviations and means computed on train only?** Anything fitted on the whole data leaks the holdout into the features.
6. **Why is absolute time not a timing feature?** Test is in the future; a model keyed on absolute time cannot carry over.
7. **Why can you not rank the feature sets from the table?** One run each, 964 test failures, scores flip between valid and test (for example XGBoost with z summaries: 0.0052 on valid, 0.0135 on test). Differences like 0.0150 against 0.0161 are too small to tell apart here.
8. **Why is a route a possible leakage risk?** If parts are sent to `L3_S32` after an earlier problem, the route is a symptom of the failure process, not an early warning. It is usable only if the prediction is made after that step.
9. **What does feature importance (gain share) tell you, and what not?** Where the trees found most of their gain in one run. Not a cause, and the features are anonymized.
10. **Why is "about 80% of failures not predicted" the key fact?** Outside the route most models rank at random and the raw columns only slightly better, so the next features must aim there, not at more route work.

## 5. To record and write

- **Interview:** "Why XGBoost instead of a neural network on this data?" About 3 minutes. Include: tabular data with many missing values, gradient boosting handles missing values and mixed scales natively, needs less tuning, trains fast, and how you would test the claim on this data (same split, a small neural network baseline).
- **Explainer:** one page on eight hyperparameters from the plan: lambda, alpha, gamma, `min_child_weight`, `max_depth`, learning rate, `n_estimators`, plus one of your choice. For each: what it changes in the tree, and what it does to overfitting.
- **Practice:** on a small public tabular dataset, change one hyperparameter at a time, plot validation PR-AUC and training time, three seeds each. Plots for at least four hyperparameters. The guide for this is [exercises/xgboost/06_experiments_and_explaining.md](../../exercises/xgboost/06_experiments_and_explaining.md).

## 6. Things that went wrong or surprised us

- Default XGBoost is deterministic (no row or column subsampling), so seeds 0, 1 and 2 gave identical scores. Repeating over seeds only means something once subsampling is on.
- XGBoost with z summaries scored 0.0052 PR-AUC on valid (prevalence 0.0031) and 0.0135 on test: a reminder that single-split scores are unstable here.
- Several Bash commands were blocked mid-session by the permission check. Running them one at a time worked.
- The first logistic model on raw summaries filled empty values with the median. That may have hurt it; not tested.
- The valid failure rate of the flagged route (13.2%) is lower than train (18.0%): a mild sign of drift.

## 7. Open items and caveats

- Interview, explainer and practice runs (section 5).
- Plan materials not ticked yet: the four XGBoost documentation pages.
- Not tested in week 3 (weeks 6 and 7 did the categorical file, the neighbour features and the purge gap): the categorical file, neighbour-in-time features (a leakage risk), other missing-value treatments for logistic regression, a purge gap at the split boundaries (week 6).
- The route was found on train and confirmed on valid. Test was not used for it in week 3. Models with the flag were scored on test from week 4 on, and in the final test of week 8 the route failed at 8.6%.
- Hours in the Google Sheet are yours to update. The plan dates were restarted on 10 Dec 2026, so week 3 starts on 24 Dec in the plan.

## 8. Rebuild from scratch

```
uv sync
uv run python scripts/features/select_columns.py            # train-only column choice, mean and std
uv run python scripts/features/make_station_features.py     # raw and z summaries
uv run python scripts/features/make_date_features.py        # timing features
uv run python scripts/experiments/station_summary_baselines.py   # a few minutes
uv run python scripts/experiments/timing_baselines.py
uv run python scripts/experiments/route_analysis.py
uv run python scripts/experiments/route_flag_check.py
uv run pytest
```

This needs the week 1 and week 2 files (Parquet, `split.parquet`, `station_counts.parquet`, `baseline_scores.parquet`). See [week2_review.md](week2_review.md).

## 9. Ready for week 4 if

- You can answer section 4 aloud and the interview recording is done.
- You can say what the route is, why it only covers a minority of failures, and why that matters for what comes next.
- You have your four plots and the one-page explainer.

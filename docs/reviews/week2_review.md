# Week 2 review

Use this to check week 2 yourself: what exists, what the numbers are, what you should be able to explain without notes, and what is still open. Plan reference: week 2 in [plan.md](../plan.md).

## 1. The "done when" check

- The rationale explains why PR-AUC, MCC and recall at an alert rate fit this problem: [metric_rationale.md](../metric_rationale.md).
- The table shows three models on the same unsampled holdout: [baselines.md](../results/baselines.md).

## 2. Deliverables

| Plan deliverable | Where | Check |
|---|---|---|
| Baseline notebook | [baselines.md](../results/baselines.md), from [baselines.py](../../scripts/experiments/baselines.py). A script and report instead of a notebook, by choice. | Three models, same valid and test splits |
| One-page metric rationale | [metric_rationale.md](../metric_rationale.md) | Can you explain each row of its table? |
| Synthetic prevalence experiment (practice) | [prevalence_experiment.md](../results/prevalence_experiment.md), [figure](../results/figures/prevalence_experiment.png), [script](../../scripts/experiments/prevalence_experiment.py) | Which metrics move? |
| Interview answer on accuracy | **Not done. Yours to do.** | Section 5 |

Supporting code: [src/metrics.py](../../src/metrics.py) (thin helpers over sklearn), [src/splits.py](../../src/splits.py) and [make_split.py](../../scripts/data/make_split.py) (time-ordered split), [make_station_counts.py](../../scripts/features/make_station_counts.py), [tests/](../../tests) (13 tests).

## 3. Key numbers

| Fact | Value |
|---|---|
| Split by first timestamp | train 709,906 parts (5,185 failures, 0.730%); valid 236,643 (728, 0.308%); test 236,616 (964, 0.407%); excluded 582 (2) |
| Failure rate by time | 0.23% to 1.04% across 20 equal-size time bins, no clear trend |
| Training data for the models | 75,325 parts, 5,185 failures (the 10% sample, train split only) |
| Costs (assumption) | 10 per false alarm, 500 per missed failure (Scania) |

Test results, all models on the same 236,616 unsampled parts (prevalence 0.407%):

| Model | PR-AUC | MCC (valid threshold) | Recall at 1% alerts | Cost vs flagging nothing |
|---|---|---|---|---|
| majority | 0.0041 | 0 | n/a | 100% |
| logistic on station counts | 0.0166 | 0.079 (valid 0.161) | 11.6% | 90.9% |
| default XGBoost, 968 features | 0.0120 | 0.063 (valid 0.155) | 10.1% | 94.5% |

Confusion matrix on test at the valid-chosen MCC threshold: logistic 73 TP, 742 FP, 891 FN; XGBoost 67 TP, 972 FP, 897 FN.

Prevalence experiment (same model and signal): ROC-AUC 0.865 to 0.869 at every prevalence; PR-AUC 0.867 (50%) to 0.092 (0.6%); MCC 0.57 to 0.15; at 0.6% prevalence accuracy at the MCC-best threshold is 0.991, below the 0.994 of predicting all passes.

## 4. Be able to explain, without notes

1. **Why is accuracy a bad metric here?** Predicting "pass" for every part is right about 99.4% of the time and catches no failure. In the experiment, at 0.6% prevalence, the best-MCC threshold has accuracy 0.991, lower than that all-pass figure.
2. **When is ROC-AUC misleading?** When negatives dominate. It stayed at about 0.87 from 50% to 0.6% prevalence while PR-AUC and MCC collapsed. It counts false alarms as a share of the huge number of passes, so it hides how many false alarms inspectors would see.
3. **What is prevalence, and what does PR-AUC 0.0166 mean?** Prevalence is the share of failures (0.407% on test). A random scorer gets a PR-AUC about equal to it, here 0.0041. So 0.0166 is about 4 times better than random, even though the number looks tiny.
4. **What question does each headline metric answer?** PR-AUC: as we work down the ranked list to catch more failures, how many flagged parts are real failures. MCC: how good is the yes or no decision at one threshold, using all four confusion cells. Recall at an alert rate: if we can inspect only 1% or 5% of parts, how many failures do we catch. Cost: is flagging cheaper than not flagging.
5. **Why choose the threshold on valid and report on test?** A threshold picked on the data you report on is tuned to it, so the score is optimistic. Valid chooses, test reports once.
6. **Why did every score fall from valid to test?** Prevalence changed (0.31% to 0.41%), the failure rate varies a lot over time, and a threshold tuned on one period meets a different base rate on the next. Do not claim a cause.
7. **Why are the models not scored on the 10% sample?** It keeps all failures and 10% of passes, so its failure rate is 5.54%. Precision and PR-AUC on it are far too high, and probabilities are inflated. Score only on the full unsampled holdout.
8. **Why a time-ordered split by first timestamp, not `Id` or random?** `Id` is not in production order. Parts made close together share batches and tool states, so a random split lets the model recognise a period. Earlier parts train, later parts test.
9. **What do the costs of 10 and 500 assume?** A missed failure is 50 times as costly as a false alarm. Bosch publishes no costs, so this is borrowed from the Scania challenge. A different ratio can change which model looks cheapest.
10. **Why can you not say logistic beats XGBoost?** One run, no intervals, 964 test failures, different feature sets, and the order flips: on valid XGBoost is ahead (0.0437 against 0.0401). Week 4 added intervals: on test the gap is larger than noise (XGBoost minus logistic -0.0081 to -0.0015), on valid it is not. So logistic was better on that period, not in general.

## 5. Interview prompt to record

"Why is accuracy a bad metric here?" Record about 3 minutes and include: the all-pass accuracy of about 99.4%, what you would report instead (PR-AUC, MCC at a validation-chosen threshold, recall at an alert rate, cost), and the prevalence. Listen back and note what you skipped. The plan's good answer also covers when ROC-AUC misleads (question 2 in section 4).

## 6. Things that went wrong or surprised us

- A constant-score model had a recall at 1% alerts of 1.45%. That was row order, not skill. The report now shows `n/a` for a model with no ranking.
- A precedence bug in the split's fraction check passed its test by accident. It is fixed, and the test now includes cases it would have failed.
- DuckDB's `summarize` rounds null percentages to 0.01%, which gave 212 instead of 227 columns under 1% filled. Use exact counts when a threshold matters.
- My first description of PR-AUC ("how well it ranks failures above passes") was really ROC-AUC's. It is fixed in the rationale.

## 7. Open items and caveats

- The interview recording (section 5).
- Plan materials not ticked yet: scikit-learn `precision_recall_curve`, `average_precision_score`, the precision-recall example, `DummyClassifier`, and the Scania IDA 2016 cost metric page.
- No confidence intervals (first ones in week 4), no calibration (week 4), no purge gap at the split boundaries (week 6).
- Hours in the Google Sheet are yours to update. The plan dates were restarted on 10 Dec 2026, so week 2 starts on 17 Dec in the plan.

## 8. Rebuild from scratch

```
uv sync
uv run python scripts/data/make_split.py
uv run python scripts/features/make_station_counts.py
uv run python scripts/experiments/baselines.py                 # a few minutes: trains XGBoost, scores 473k parts
uv run python scripts/experiments/prevalence_experiment.py
uv run pytest
```

This needs the week 1 Parquet files (`train_numeric`, `train_date`, `train_date_summary`, the sample). See [week1_review.md](week1_review.md).

## 9. Ready for week 3 if

- You can answer section 4 aloud and the recording is done.
- You can say why every later score will come from the same time-ordered holdout and be reported with its prevalence.
- You have read the XGBoost docs the plan lists for week 3 (boosted trees, parameter tuning, parameters, sklearn interface).

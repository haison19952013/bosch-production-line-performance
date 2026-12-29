# Week 4 review

Use this to check week 4 yourself: what exists, what the numbers are, what you should be able to explain without notes, and what is still open. Plan reference: week 4 in [plan.md](../plan.md). The project part is done; the synthetic practice, the interview answer and the manager item are yours.

**Later result (week 8.1, 24 Dec 2026):** the advice of this week, a 10% sample with the full failure weight, was replaced. On four time blocks, with more careful tree settings, training without a weight ranked better (PR-AUC 0.1039 against 0.0931, both with 10% of the passes). The numbers below are right for default XGBoost on one split; do not quote the advice as current. See the [week 8 review](week8_review.md), questions 1 to 4.

## 1. The "done when" check

The plan says: the table compares at least three methods on the same validation data, the threshold is chosen on validation and reported on test, and you can explain how downsampling changes calibration.

- **Three methods on the same validation data:** done. Downsampling (3%, 5%, 10%, 30% and 100% of passes kept) and class weights (none, square root, full ratio) are compared on all 236,643 unsampled valid parts: [imbalance_comparison.md](../results/imbalance_comparison.md). Oversampling is not in the table (see section 7).
- **Threshold chosen on valid, reported on test:** done, three rules: [calibration_thresholds.md](../results/calibration_thresholds.md).
- **Explain how downsampling changes calibration:** yours to do aloud. Section 4, question 3, has the answer.

## 2. Deliverables

| Plan deliverable | Where | Check |
|---|---|---|
| Comparison table | [imbalance_comparison.md](../results/imbalance_comparison.md), from [imbalance_comparison.py](../../scripts/experiments/imbalance_comparison.py) | 11 rows, same valid set, default XGBoost |
| Calibration plots | [reliability.png](../results/figures/reliability.png), [calibration_thresholds.md](../results/calibration_thresholds.md), from [calibration_thresholds.py](../../scripts/experiments/calibration_thresholds.py) | Before (raw) and after (formula, Platt) on valid and test |
| Recommended approach | Section 3 below and the log in [PROGRESS.md](../../PROGRESS.md) | 10% sample, full-ratio weight, formula correction, threshold rule |
| Synthetic 0.6% practice | **Not done. Yours to do.** | Section 5 |
| Interview answer | **Not done. Yours to do.** | Section 5 |
| Ask your manager for a user group and a date | **Not done. Yours to do.** | Not a repo item |

Supporting code: [src/features/tables.py](../../src/features/tables.py) (the working feature set), [src/research/bootstrap.py](../../src/research/bootstrap.py) and [bootstrap_intervals.py](../../scripts/experiments/bootstrap_intervals.py), [src/research/reporting.py](../../src/research/reporting.py), [tests/](../../tests) (16 tests).

## 3. Key numbers

Setup: default XGBoost, features = route flag + 51 route counts + 702 raw columns. Training = train split, every failure plus a share of the passes chosen by a hash of `Id`. Scored on the full unsampled valid (728 failures, prevalence 0.308%).

| Passes kept | `scale_pos_weight` | Failure share in train | Valid PR-AUC | Recall at 1% alerts |
|---|---|---|---|---|
| 3% | 1 | 20.0% | 0.0418 | 21.2% |
| 5% | 1 | 13.0% | 0.0392 | 20.9% |
| 10% | 1 | 6.9% | 0.0356 | 19.6% |
| 10% | 3.7 | 6.9% | 0.0379 | 20.1% |
| **10%** | **13.5 (full ratio)** | 6.9% | **0.0408** | 19.9% |
| 30% | 1 / 6.4 / 40.7 | 2.4% | 0.0209 / 0.0325 / 0.0361 | 18.8% / 19.2% / 18.0% |
| 100% | 1 / 11.7 / 135.9 | 0.73% | 0.0096 / 0.0133 / 0.0273 | 8.9% / 14.4% / 15.8% |

- Weighting failures more raised PR-AUC at each share where weights were tried (10%, 30% and 100%); keeping more passes lowered PR-AUC even with weights. The cause is not investigated. The valid bootstrap interval is about ±0.01 wide, so small steps are noise.
- Working setup: 10% sample with the full-ratio weight. All runs use default XGBoost settings. Tuning is week 8 in the plan.

Calibration (later half of valid, then test; prevalence 0.37% and 0.41%):

| Probabilities | Mean predicted (valid / test) | Brier x 1000 (valid / test) |
|---|---|---|
| raw model score | 23.6% / 21.9% | 75.9 / 67.9 |
| formula: odds x 0.10 / 13.5 | 0.32% / 0.27% | 3.61 / 4.05 |
| Platt (fitted on earlier half of valid) | 0.24% / 0.21% | 3.62 / 4.04 |
| base rate alone | 0.37% / 0.41% | 3.68 / 4.06 |

Thresholds chosen on valid, reported on test (costs 10 per false alarm and 500 per miss, Scania, an assumption):

| Rule | Test alert rate | Test recall | Test precision | Test MCC | Test cost vs flagging nothing | Valid cost vs nothing |
|---|---|---|---|---|---|---|
| best MCC on valid | 0.34% | 7.5% | 8.9% | 0.078 | 94.1% | 85.1% |
| best cost on valid | 0.45% | 8.8% | 8.0% | 0.080 | 93.2% | 84.3% |
| calibrated p at least 10 / 510 (1.96%) | 0.41% | 8.8% | 8.8% | 0.084 | 93.0% | 85.1% |

Bootstrap, 500 paired resamples: valid PR-AUC for logistic on counts, XGBoost on 968 raw columns and the combined model are 0.0401, 0.0437 and 0.0356 with overlapping intervals; on test logistic (0.0166) is ahead of XGBoost on 968 raw columns (0.0120), and the order flips between valid and test: [bootstrap_intervals.md](../results/bootstrap_intervals.md).

## 4. Be able to explain, without notes

1. **Why does a model trained on a 10% sample of passes give probabilities of 20% when the real rate is 0.4%?** The sample shows the model 6.9% failures instead of 0.73%, and the weight of 13.5 counts each failure as 13.5 parts, so it believes failures are far more common than they are. Its mean prediction is about 60 times too high.
2. **What does `scale_pos_weight` do to the probabilities, and to the ranking?** It multiplies the odds of failure by the weight and pushes scores up. The ranking of parts is mostly kept, so PR-AUC and recall at an alert rate are meaningful, but the numbers can no longer be read as chances.
3. **How does downsampling change calibration, and how do you undo it?** Keeping a share β of the passes multiplies the odds of failure by 1/β; weighting multiplies them by the weight w. The true odds are the model's odds times β / w. Here that is 0.10 / 13.5. It needs no fitting.
4. **Why did the formula work as well as Platt scaling and isotonic regression?** Sampling and weighting change the odds by a known factor, so most of the inflation can be undone without fitting. All three still predict too low (test: 0.27%, 0.21% and 0.23% against 0.41% observed), because the failure rate rose after the period they learned from. Platt and isotonic were fitted on the earlier half of valid, which has a lower failure rate, so they are lowest.
5. **What does the reliability curve show?** Parts are put in bins by score; each point is the mean predicted probability against the observed failure rate. On the diagonal means calibrated. The raw curve is far to the right of the diagonal; the corrected one sits near it. The top 0.5% of parts (including the flagged route) have an observed rate clearly above the rest (13% on valid, 7.6% on test). On valid the next bin is also higher, at about 2%; on test it is not. Every other bin is observed at about 0.2% to 0.5%.
6. **Why are the probabilities calibrated but still not very useful?** The Brier score is 3.61 against 3.68 for always predicting the base rate on valid, and 4.05 against 4.06 on test. Calibration fixes what the numbers mean, not how well they separate failures.
7. **How is a threshold chosen without touching test?** By cost or by MCC on valid, then applied unchanged to test. The theory rule needs no tuning: flag a part when its calibrated probability is at least cost of a false alarm / (cost of a false alarm + cost of a miss) = 10 / 510 = 1.96%. It did as well on test as the two tuned rules.
8. **Why did the cost saving drop from about 15% on valid to about 7% on test?** Prevalence differs between the periods (0.31% on valid, 0.41% on test) and the signal drifts; a threshold learned on one period meets another. A single split cannot say how big this effect is.
9. **Why not keep all the passes?** It was slower (18 s against 4 s) and scored lower: valid PR-AUC 0.0273 with the full weight against 0.0408 for the 10% sample. The cause was not known then. Week 8.1 tested it with other tree settings: without a weight, all passes score 0.1097 against 0.1039 for 10%, so extra passes are not harmful in themselves.
10. **Why no tuning yet?** All models use default XGBoost settings. Tuning is week 8, with a time-based validation split, because valid has only 728 failures and drifts.

## 5. To record and write

- **Interview:** "Class weights or downsampling, and how does each change the predicted probabilities?" About 3 minutes. Include both change the odds by a known factor, the formula in question 3, why ranking metrics survive, what your reliability plot showed, and what you would do about drift.
- **Practice:** on a synthetic 0.6% dataset (for example `make_classification`), compare class weights, downsampling, oversampling and threshold tuning with the same split and metric. Note why oversampling a million sparse rows is impractical (memory and time, duplicated rows, overfitting to the repeated failures).
- **Manager item:** ask your manager for a named user group and a date for an internal rollout.
- **Plan materials, not ticked:** scikit-learn `CalibratedClassifierCV`, `calibration_curve`, `TunedThresholdClassifierCV`, `compute_class_weight`. The scikit-learn user guide on probability calibration and the imbalanced-learn documentation are the plan's resources.

## 6. Things that went wrong or surprised us

- Keeping more passes lowered PR-AUC. At 100% of passes with the full weight it was 0.0273 against 0.0408 at 10%.
- XGBoost with these settings is not bit-exact between runs (multithreaded): valid PR-AUC moved from 0.0420 to 0.0425 between two runs. The thresholds and conclusions did not change.
- A correction I made to an earlier claim: models on counts, summaries and timing rank at random outside the flagged route, but XGBoost on the raw columns does not (valid PR-AUC 0.0076 against 0.0025).
- I committed the calibration work straight onto `main` by forgetting to create the branch, then moved it onto a branch and merged it properly. Nothing had been pushed.
- Test has been read for model comparison in the bootstrap and for the threshold report. It must not drive any further choice.

## 7. Open items and caveats

- Oversampling is not compared. The plan lists it with the other methods, and the synthetic practice covers it.
- The MCC column in the imbalance table uses the best threshold on valid itself, so it is an upper bound, not an honest estimate. The honest thresholds and test numbers are in the thresholds table.
- The thresholds table has one run, no intervals, 964 test failures. The model chosen here is not tuned.
- Costs of 10 and 500 are borrowed from the Scania challenge.
- The deployment point (when in the process a prediction would be made) is not decided. The route flag is only usable after the part has passed `L3_S32`; see the leakage note in [PROGRESS.md](../../PROGRESS.md). Decided in week 6: the prediction is made at the final check, when all stations are known ([roadmap](../roadmap.md)).
- Hours in the Google Sheet are yours to update. The plan dates were restarted on 10 Dec 2026, so week 4 starts on 31 Dec in the plan.

## 8. Rebuild from scratch

```
uv sync
uv run python scripts/features/select_columns.py
uv run python scripts/experiments/combined_model.py           # writes combined_scores.parquet, needed by the bootstrap
uv run python scripts/experiments/imbalance_comparison.py     # a few minutes, loads 700k parts for the 100% rows
uv run python scripts/experiments/calibration_thresholds.py   # a minute or two
uv run python scripts/experiments/bootstrap_intervals.py      # several minutes
uv run pytest
```

This needs the week 1 to 3 files (Parquet, `split.parquet`, `station_counts.parquet`, `baseline_scores.parquet`). See [week3_review.md](week3_review.md).

## 9. Ready for week 5 if

- You can answer section 4 aloud and the interview recording is done.
- You can say why the probabilities needed correcting and how, and why correct probabilities were still not very informative here.
- You can say what the reliability plot shows about the rest of the parts.

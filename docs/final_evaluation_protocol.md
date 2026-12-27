# Protocol for the final test of the XGBoost model

**Status: approved by the user, 27 December 2026** (written the same day, before the run)

**The run is done** (27 December 2026): [result](results/final_test.md). Nothing below was changed after the approval.

**Code commit:** `e421dc92145c913e95ccaa19bc1aa572f653f5c2`

This page fixes what will be tested, how it is scored and what may be concluded, before any result is seen. The test runs **once**. Its result changes nothing in the model.

## 1. What is tested

One recipe, `part_failure_xgb`: 3 × 277 trees of depth 4 on 767 columns. All settings are in [config.json](../config.json), and the training code is [working_model.py](../src/model/working_model.py). Four versions of it are scored:

| Version | Trained | Columns |
|---|---|---|
| **A. Trained once (the main result)** | At the start of the test period, then never again | All 767 |
| B. Retrained | Again at the start of each of 17 batches | All 767 |
| C. Trained once, without S38 | As A | 763 |
| D. Retrained, without S38 | As B | 763 |

- **Why B:** in the [replay](results/replay.md) of earlier parts, retraining at every batch was the largest gain (cost 75.0% instead of 84.4%).
- **Why C and D:** nearly all parts measured at station L3_S38 are repeat records of an earlier part ([s38_copies.md](results/s38_copies.md)). C and D leave out its three measurements and its count. The total count per part still includes them, so a small trace remains.

## 2. The data

| | Parts | Used for |
|---|---|---|
| Earlier parts with a known result | 943,738 | Training A and C, and the first models of B and D |
| Earlier parts without a known result | 2,811 | Left out of the first models |
| **Test period** | **236,616, with 964 failures (0.407%)** | Scoring |

- **The test period** holds the last 20% of the parts by start time (after 1356.56).
- **A result is known** 4.49 time units after a part's last measurement. This delay is our assumption: it is the median time a part spends on the line.
- **Batches:** 17, about 13,900 parts each, ordered by final check. This is the batch size of the replay, rounded to a whole number of batches.
- **B and D learn from the test period as it goes on.** At the start of a batch they may use every result known by then, and never one from the batch they score.
- **The saved model file is not the one tested.** It was also trained on the 2,811 parts without a known result. The report gives its PR-AUC in one line, as a check that it behaves like version A.

**This period is not unseen.** Models of weeks 2 to 4 were scored on it, and their best PR-AUC was 0.0166. No choice since 20 December 2026 used it.

## 3. The alert rule

For each batch, the scores are shifted so that their mean equals the failure rate of the last 100,000 parts with a known result. A part is flagged when its shifted probability is at least 10/510 = 1.96%. This is the rule chosen on the folds ([operating_point.md](results/operating_point.md)). It assumes 10 per false alarm and 500 per missed failure; Bosch published no costs.

## 4. What is reported

- **Main numbers, for all four versions:** PR-AUC, MCC and cost, each with a 95% interval, plus recall at 1% and 3% alerts, failures caught and false alarms. Always next to the failure rate.
- **Intervals:** 1,000 resamples of single parts and 1,000 of 20 whole periods. The wider one is reported.
- **Differences:** B against A, D against B, C against A and D against C, on the same resamples.
- **Details for A and B:** first records only, three groups of parts, cost ratios 1:20, 1:50 and 1:100, and every batch. Calibration is shown for A.
- **Comparison:** the four blocks of the folds and the rehearsal, next to the test.

## 5. What may be concluded

| Question | Answer is yes if |
|---|---|
| 1. Does the model rank better than chance? | The PR-AUC interval of A lies above the failure rate |
| 2. Do its alerts save money at our assumed costs? | The cost interval of A lies below 100% |
| 3. Does retraining help? | The interval of the cost difference, B minus A, lies below 0 |
| 4. Does the ranking depend on the S38 columns? | The interval of the PR-AUC difference, C minus A, lies below 0 |

- "No" means **not shown**, not "shown to be wrong".
- Everything else in the report is description, not evidence for a new claim.
- The headline of the model card is version A, whichever version scores best.
- If question 3 is answered no, the model card says that the gain from retraining was not confirmed.

## 6. What we expect

The same script was rehearsed one split earlier: trained on the train split, scored on the validation split ([report](results/final_test_rehearsal.md)). The settings were chosen on parts that include this period, so these numbers are probably a little too good.

| | Failure rate | PR-AUC | MCC | Cost |
|---|---|---|---|---|
| Four blocks, trained once per block | 0.616% | 0.1116 | 0.213 | 80.8% |
| Rehearsal, A: trained once | 0.308% | 0.0807 | 0.191 | 82.2% |
| Rehearsal, B: retrained | 0.308% | 0.0824 | 0.191 | 82.0% |
| Rehearsal, C: trained once, without S38 | 0.308% | 0.0657 | 0.185 | 82.5% |

- **Our guess for version A on the test:** PR-AUC 0.03 to 0.08 and cost 82% to 92%. The older models lost more than half of their PR-AUC between validation and this period, so a drop is likely.
- **Retraining may show nothing.** In the rehearsal it caught 2 more failures (143 against 141) and question 3 was answered no. Most of its gain in the replay came from one burst of failures. The test shows a gain only if something similar happens again.
- **S38 will probably matter.** Without it the rehearsal lost 0.0151 PR-AUC, but the cost hardly changed.

## 7. The one run

1. You approve this page. The status line above changes to "approved" with the date.
2. `uv run python scripts/experiments/final_test.py --final` runs. It stops if the page is not approved, if the code, settings or data differ from the approved ones, or if a result already exists.
3. It writes `docs/results/final_test.md`, which is committed whatever it says.

**If the run crashes before a result is written,** it may be repaired and started again. The repair is noted here.
**If a mistake is found after a result was seen,** both results are reported, and the second is labelled as a repeat.

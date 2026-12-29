# Week 8 review

Use this to check week 8 yourself: what exists, what the numbers are, what you should be able to explain without notes, and what is still open. Plan reference: week 8 in [plan.md](../plan.md). Subtasks 8.1 to 8.3b are done. The model card and case study (8.4) are drafted and wait for your review. So week 8 is **not closed yet**, and this sheet gets an update when it is.

The error analysis (8.2) was done first, then the sampling and tuning (8.1). 8.1 changed the model, so 8.2 was run again. All numbers here are from the second run unless marked "old XGBoost model".

## 1. The "done when" check

| The plan says | Status |
|---|---|
| Answer every self-test question due by week 8 aloud, average at or above the pass mark (4) | **Yours to do.** Questions 1 to 13 in section 7 of the plan |
| The final test report comes from one run of the pre-registered pipeline | **Done** 27 Dec 2026: [final_test.md](../results/final_test.md) |

## 2. Deliverables

| Subtask | Where | Check |
|---|---|---|
| 8.1 Sampling methods | [src/research/smote.py](../../src/research/smote.py), [sampling_methods.md](../results/sampling_methods.md) | 18 methods, evaluation blocks never resampled |
| 8.1 Settings search | [src/research/tuning.py](../../src/research/tuning.py), [bayes_search.md](../results/bayes_search.md) | `BayesSearchCV`, 40 settings tried, rule written before the run |
| 8.1 New XGBoost model | [src/model/working_model.py](../../src/model/working_model.py) | Settings in [config.json](../../config.json) |
| 8.1 Alert rule, checked again | [operating_point.md](../results/operating_point.md) | Same criterion as 7.2, other winner |
| 8.1 Importance, run again | [importance_stability.md](../results/importance_stability.md), [station_note.md](../station_note.md) | |
| 8.2 Error analysis | [error_analysis.md](../results/error_analysis.md), [s24_burst.md](../results/s24_burst.md) | By slice, block and line; worst misses and false alarms |
| 8.2 Retraining test | [retraining_probe.md](../results/retraining_probe.md), [retraining_checks.md](../results/retraining_checks.md) | Uses only labels known at that moment |
| Kaggle files | [kaggle_submission_v3.md](../results/kaggle_submission_v3.md) | Submitted, scores in section 3 |
| 8.3 Protocol and final test | [protocol](../final_evaluation_protocol.md), [final_test.md](../results/final_test.md), [rehearsal](../results/final_test_rehearsal.md) | Approved before the run, run once |
| 8.3b Model trained on all labelled parts | [kaggle_submission_v4.md](../results/kaggle_submission_v4.md) | In use as `part_failure_xgb/20261227-082113`; it has no honest score of its own |
| 8.4 Model card and case study | [model_card.md](../model_card.md), [case_study.md](../case_study.md) | Drafted 27 Dec 2026, waiting for your review |
| Your own bootstrap | **Not done. Yours to do.** | Section 5 |
| Mock interview 1 | **Not done. Yours to do.** | Section 5 |

94 tests passed at the end of 8.2, 357 after 8.3b (27 Dec 2026).

## 3. Key numbers

**The XGBoost model now** has the same 767 columns as in week 7. It trains on every failure plus about 33 random passes per failure, without a failure weight: 277 trees, learning rate 0.01, depth 4, three seeds averaged.

On the rolling folds (567,917 parts, 3,500 failures, prevalence 0.616%), each model with its own alert rule:

| | Old XGBoost model (week 7) | New XGBoost model |
|---|---|---|
| PR-AUC | 0.0880 | **0.1116** |
| PR-AUC per block | 0.1146, 0.0917, 0.0918, 0.0789 | 0.1457, 0.1237, 0.0964, 0.0827 |
| Recall at 1% / 3% alerts | 0.211 / 0.236 | 0.215 / 0.241 |
| MCC at the alert rule | 0.216 | 0.213 |
| Alerts raised | 2,940 | 3,144 |
| Failures caught | 706 | 722 |
| Cost against flagging nothing | 81.1% | 80.8% |

**Is the gain real?** PR-AUC difference between the search result and the old XGBoost model (before two settings were rounded):

| Check | Difference | 95% interval |
|---|---|---|
| Resampling single parts | +0.0231 | +0.0181 to +0.0285 |
| Resampling whole time periods | +0.0231 | +0.0085 to +0.0372 |
| Whole time periods, blocks 3 and 4 only | +0.0075 | -0.0035 to +0.0133, **not proven** |

**Sampling methods** (columns and trees of the old XGBoost model, only the sampling changes):

| Method | PR-AUC | Cost |
|---|---|---|
| Old XGBoost model: 10% of the passes, full weight | 0.0880 | 81.1% |
| All passes, full weight | 0.0874 | 81.4% |
| All passes, no weight | 0.1097 | 88.5% |
| 30% of the passes, no weight (picked by the rule, not adopted) | 0.1086 | 89.9% |
| Copying failures to 1:1 | 0.0923 | 81.0% |
| SMOTE that keeps missing cells | 0.0779 | 87.5% |
| SMOTENC | 0.0733 | 90.8% |

**Alert rule:** shift the scores of a batch so that their mean equals the failure rate of the last 100,000 parts with a known label, then flag at 1.96%. Worst block 85.9% against 86.5% without the shift. Of the flagged parts, 23.0% fail.

**Where the XGBoost model works and where it does not:**

| Group of parts | Failures | Caught | False alarms |
|---|---|---|---|
| Special route (S32 without S33) | 602 | 593 (99%) | 1,807 |
| Elsewhere, measured at S24 | 1,062 | 126 (12%) | 547 |
| All other parts | 1,836 | 3 (0.2%) | 68 |

**Retraining the XGBoost model more often:**

| Training | PR-AUC | Failures caught | False alarms | Cost |
|---|---|---|---|---|
| Once per block | 0.1116 | 727 | 2,460 | 80.6% |
| Ten times per block | 0.1477 | 933 | 2,831 | 75.0% |
| Once, blocks 2 to 4 only | 0.1076 | 418 | 1,731 | 82.7% |
| Ten times, blocks 2 to 4 only | 0.1131 | 427 | 1,808 | 82.3% |

(727 here and 722 above are the same model. The batches for the shift are ordered by final check here and by start time there.)

**Kaggle MCC** (late submissions, an external check only):

| File | Private | Public | Expected from random folds |
|---|---|---|---|
| New XGBoost model, MCC-best threshold (9.88%) | **0.248** | **0.236** | 0.259 |
| New XGBoost model, cost rule | 0.212 | 0.204 | 0.216 |
| Final model (all labelled parts, 8.3b), MCC-best threshold | 0.245 | 0.237 | not known |
| Final model, cost rule | 0.213 | 0.202 | not known |
| Week 7 XGBoost model, cost rule | 0.222 | 0.213 | 0.234 |
| Neighbour model (record copies, benchmark only) | 0.237 | 0.244 | about 0.26 |

**The final test (8.3)**, one run on the last 20% of the parts:

| | Four blocks | Rehearsal (valid) | **Final test** |
|---|---|---|---|
| Failure rate | 0.616% | 0.308% | 0.407% |
| PR-AUC | 0.1116 | 0.0807 | **0.0301** (0.0171 to 0.0517) |
| MCC | 0.213 | 0.191 | **0.108** |
| Failures caught | 722 of 3,500 | 141 of 728 | **103 of 964** |
| Cost | 80.8% | 82.2% | **90.9%** (87.1% to 94.1%) |
| Failure rate on the special route | 20.5% | 13.2% | 8.6% |
| Share of all failures on that route | 17.2% | 19.2% | 11.1% |
| Cost of flagging that whole route, no model | 84.1% | 83.3% | 91.2% |

The last three rows were worked out after the result was seen. They describe the drop and are not part of the protocol.

## 4. Be able to explain, without notes

1. **What does under-sampling change, and what must you fix afterwards?** It makes training faster and shifts the predicted probabilities up. The odds correction brings them back, so that 1.96% still means what it should. The evaluation blocks are never resampled.
2. **Why did SMOTE lose here?** It invents failures between known failures. With 767 columns, most cells empty, and failures that mostly look like ordinary parts, the invented rows are probably not realistic (likely, not tested). It also needs filled cells, but filling alone cost little (0.086 against 0.088).
3. **Did the failure weight help?** Not for ranking. With the full weight, using 3% to 100% of the passes gives 0.087 to 0.093. Without a weight it gives 0.100 to 0.110.
4. **Why was the method picked by the rule not used?** It ranks well but costs 89.9%. In block 2 it raised about 23,500 alerts where the old XGBoost model raised 1,079. The rule had no condition on cost. That was a gap in the rule.
5. **How does Bayesian search differ from random search?** It starts with random settings (12 here), then uses the results so far to choose the next ones. The best random setting reached 0.1064, the best of all 40 reached 0.1118.
6. **How did we limit overfitting to the validation folds?** A rule written before the run, a limited number of trials, time-ordered folds, a check that picks on blocks 1 and 2 and judges on 3 and 4 (the same trial wins), and no second search. That check is weak, because the search had used all four blocks to propose the settings. The locked test then gave a much lower score (question 13), so these steps limit the problem but do not remove it.
7. **Why are there two intervals, and which one do you trust?** Failures come in bursts, so parts close in time are not independent. Resampling single parts ignores this and gives an interval that is too narrow. Resampling whole periods is wider and more honest.
8. **Why is PR-AUC 27% higher and the cost almost the same?** The cost depends only on which parts cross one threshold. Most of the caught failures are on the special route, and the old XGBoost model already caught nearly all of those (585 of 602, now 593).
9. **Why does the XGBoost model miss about 4 of 5 failures?** Half of all failures (52%) are off the special route and not measured at S24. There the XGBoost model catches 3 of 1,836. In blocks 2 to 4, even labels from the same block help little, so these columns hold little more signal for this model.
10. **Why does frequent retraining help?** Nearly all of the gain comes from one burst at S24 in block 1. A frozen model had not seen that pattern. In blocks 2 to 4 the gain is 9 more failures and 77 more false alarms. On the final test it gained nothing: 103 failures caught either way, with 18 more false alarms.
11. **What do delayed labels do to it?** In block 1 the cost is 62.2% with the assumed delay of 4.49, 70.3% at 10, 75.6% at 40, and 77.1% with no retraining inside the block. Slow labels remove most of the benefit.
12. **Why did the Kaggle score go up for one file and down for the other?** MCC does not know our costs. The cost rule flags nearly twice as many parts (6,505 against 3,396) because a miss costs 50 times a false alarm. Kaggle also mixes its parts in time with ours, so its score says little about later production.
13. **Why is the final score so much lower than on the blocks?** Several things changed at once. The special route fails less often there (8.6% against 20.5%) and holds fewer of the failures. Off the route, station S24 gave 126 of the 722 catches in the blocks, but in the test only 2,664 parts with 12 failures were measured there, and none was caught. Part may also be luck from choosing on the blocks. The test cannot separate these. (S24 does not explain everything: on the rehearsal period it gave only 7 of 141 catches.)
14. **Is the model better than a simple rule?** Not shown on cost: flagging the whole special route costs 91.2%, the model 90.9%, and the logistic regression of week 2 also 90.9%. PR-AUC is higher (0.0301 against 0.0166), but the logistic regression had less and older training data, and the difference was not tested. The interval of the new model starts at 0.0171, close to 0.0166.

## 5. To do and record (yours)

- **Your own bootstrap (the plan's practice item):** resample parts, then blocks of time, and return an interval for PR-AUC and MCC. Write it before you read [src/research/bootstrap.py](../../src/research/bootstrap.py) (`time_block_interval` is the version with blocks of time), then compare.
- **Theory:** search with early stopping, bootstrap intervals, reading learning curves.
- **Plan materials:** the Optuna page and the scikit-learn page on `learning_curve`. Tick them in the sheet when read.
- **Mock interview 1 (45 minutes), recorded:** classification, imbalance, XGBoost, leakage.
- **Checkpoint 1:** rate self-test questions 1 to 13. This week adds 12 (noisy or delayed labels, use 10 and 11 above) and 13 (tuning without overfitting, use 5 to 7 above).
- **Google Sheet:** mark 8.1 to 8.3b as done and 8.4 as waiting for your review.
- **Read** [final_test.md](../results/final_test.md) and explain the drop in your own words.

## 6. Things that went wrong or surprised us

- The rule for sampling methods forgot cost, and picked a method that would have flooded the inspectors.
- The gain of the new XGBoost model was first described as also holding on recent data. The interval over whole periods shows that this is not proven.
- The first retraining run scored parts when they start. The prediction moment of this project is the final check. Both runs are reported.
- "The new XGBoost model uses S38 less" was a guess and it was wrong. Refitting without its 4 columns costs 0.0189 PR-AUC (old XGBoost model: 0.0134).
- A new weakness appeared: 184 false alarms on special-route parts at S38, where the old XGBoost model had 2. The cause is not known.
- Training used nearly the whole CPU. It is now limited to half of the CPU and memory.

## 7. Open items and caveats

- **Decision 1 (made 27 Dec 2026: yes):** run the final test for both the XGBoost model trained once and the XGBoost model retrained often. They answer different questions.
- **Decision 2 (made 27 Dec 2026: yes):** also report the final score without the S38 columns, because nearly all records there are repeat records.
- **Next:** your review of the model card and the case study (8.4).
- **Edge of the search space:** five of the nine chosen settings lie at the edge of the ranges we searched (one of them is "no failure weight", a natural limit), so better ones may exist outside. We did not search again, because more tries on the same blocks make lucky wins more likely.
- **The alert rule needs labels that keep arriving.** Without them, use 1.96% without the shift.
- **The alert rule depends on the assumed cost ratio** of 1:50.
- **The S24 band was read off the failures afterwards.** It explains block 1 and is not a feature or a rule.
- **The old scores cannot be rebuilt with today's code.** `working_model_fold_scores_week7.parquet` is needed by the sampling and search scripts. If it is lost, run `operating_point.py` from commit `20e3e80` and rename its output.
- Our test split was read once in week 8, by the final test. It cannot serve as a fresh test again.

## 8. Rebuild from scratch

```
uv sync
uv run python src/build.py                                         # skips files that exist
uv run python scripts/experiments/sampling_methods.py              # needs the old scores, see section 7
uv run python scripts/experiments/bayes_search.py                  # long; needs the old scores
uv run python scripts/experiments/operating_point.py               # writes the scores the next ones need
uv run python scripts/experiments/importance_stability.py          # about 6 minutes
uv run python scripts/experiments/error_analysis.py                # about 4 minutes
uv run python scripts/experiments/s24_burst.py
uv run python scripts/experiments/retraining_probe.py              # about 8 minutes
uv run python scripts/experiments/retraining_checks.py             # after retraining_probe
uv run python scripts/experiments/kaggle_submission_v3.py          # about 4 minutes; writes files, uploads nothing
# commit or restore the rewritten reports here: the next two scripts stop on uncommitted changes
uv run python scripts/experiments/final_test.py                    # about 20 minutes; the rehearsal on valid
# again: commit or restore the rewritten report
uv run python src/train.py                                         # the model on all labelled parts (8.3b)
uv run python src/registry.py promote part_failure_xgb/<version> --reason "rebuilt" --parts data/parquet/test_numeric.parquet data/parquet/test_categorical.parquet
uv run python scripts/experiments/kaggle_submission_v4.py          # about a minute; uses the model in use
uv run pytest
```

The final test itself (`final_test.py --final`) was run once and must not be repeated; the script refuses.

Run the heavy scripts one after another. `src/build.py` needs the raw CSV files converted first (`--from-csv`).

## 9. Ready to close week 8 if

- You can answer section 4 aloud, and mock interview 1 is recorded.
- Self-test questions 1 to 13 average at least 4.
- 7.4 has a go or no-go, the final protocol is committed, and the final test was run once (all done).
- You reviewed the model card and the case study (both drafted).

Weeks 8b to 8d are done and did not have to wait for these.

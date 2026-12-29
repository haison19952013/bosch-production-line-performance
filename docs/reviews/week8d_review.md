# Week 8d review

Use this to check week 8d yourself: what exists, what the numbers are, what you should be able to explain without notes, and what is still open. Plan reference: week 8d in [plan.md](../plan.md). All three subtasks are done. 8d.4 (the neighbour model in the service, and a runbook) was removed from the plan on 26 Dec 2026.

The model did not change this week. It got everything around it that a model in use needs: checks on new data, a rule for retraining, a way back, and a list of all runs.

## 1. The "done when" check

| The plan says | Status |
|---|---|
| The replay report shows drift per window and the cumulative cost of three policies | Mostly, with seven policies. The report gives the total cost per policy and the failures caught per batch, not a running total of the cost. Drift is reported in the monitoring check |
| The detectors fire on injected drift | Partly. The loss of S33, a wrong unit and a changed code format are always found. The loss of S24 and a moderate shift in one column are not |

## 2. Deliverables

| Subtask | Where | Check |
|---|---|---|
| 8d.1 Which model is in use, promote, roll back | [src/registry.py](../../src/registry.py), [src/model/registry.py](../../src/model/registry.py) | [promotion_check.md](../results/promotion_check.md), 10 tests, end-to-end test |
| 8d.1 List of all runs (MLflow) | [src/model/tracking.py](../../src/model/tracking.py), [src/runs.py](../../src/runs.py), [fold_run.py](../../scripts/experiments/fold_run.py) | 3 tests, end-to-end test |
| 8d.2 Monitoring | [src/monitor.py](../../src/monitor.py), [src/model/monitoring.py](../../src/model/monitoring.py) | [monitoring_check.md](../results/monitoring_check.md) |
| 8d.3 Replay of retraining policies | [src/research/replay.py](../../src/research/replay.py) | [replay.md](../results/replay.md) |
| Interview answers | **Not done. Yours to do.** | Section 5 |

304 tests pass.

## 3. Key numbers

**Retraining**, 567,917 parts in 40 batches, 3,500 failures, prevalence 0.616%. Cost is against flagging nothing:

| Policy | New models | Cost |
|---|---|---|
| Never | 0 | 84.4% |
| Every batch | 39 | **75.0%** |
| When the monitor warns | 6 | 75.2% |
| Every batch, but only if the new model did better first | | 79.3% |
| Without the first 12 batches: retraining against never | | 84.6% to 85.0% against 87.9% |

**Promotion checks**, on the 40 models of the replay:

| Models | Stopped |
|---|---|
| Broken on purpose | 156 of 156 |
| Healthy, up to 20 batches apart | 0 of 590 |
| Healthy, more than 20 batches apart | 11 of 190 |

**The first three runs in the list**, rolling folds, same 3,500 failures:

| Run | PR-AUC | Recall in the top 1% | MCC | Cost | PR-AUC per fold |
|---|---|---|---|---|---|
| XGBoost model | 0.1116 | 0.215 | 0.213 | 80.8% | 0.146, 0.124, 0.096, 0.083 |
| Trees of depth 6 | 0.1142 | 0.216 | 0.210 | 80.6% | 0.143, 0.130, 0.093, 0.079 |
| 10% of the passes | 0.1056 | 0.213 | 0.216 | 80.9% | 0.140, 0.110, 0.097, 0.085 |

The run of the XGBoost model gives the numbers known since week 8. The other two are examples for the list, not candidates: see question 9 below.

## 4. Be able to explain, without notes

1. **What does the registry do that a folder of models does not?** It says which model is in use, which ones were before, and why it changed. Training a model does not put it in use.
2. **How do you roll back?** One command and a restart of the service. The earlier model is checked first: if a file is damaged, nothing changes.
3. **Why does a second rollback not return to the bad model?** The registry keeps a stack of earlier models. A model that was rolled back is not put on it.
4. **How do you decide to ship a new model?** Retrain at every batch, stop it only if it looks broken. In the replay, asking it to win first cost about 4 points, because the proof came after the worst batch.
5. **How do you see that a model is broken without results?** Score the same parts with the old and the new model. A healthy successor shares at least 10% of the riskiest parts (chance: 1%) and has a mean probability within a factor of 2.5.
6. **What do these checks miss?** A model that is only somewhat worse. The monitor can notice it once results are known.
7. **What is the difference between the list of runs and the registry?** The list is the notebook of everything that was tried. The registry names the one model that is used.
8. **What belongs to a run?** Settings, commit, whether files were uncommitted, results, and which model came out. Without the commit you cannot repeat it.
9. **Depth 6 has a higher PR-AUC than the XGBoost model in use (depth 4). Why not switch?** It is worse in three of the four folds, MCC falls, and cost is the same within 0.2 points. The gain comes from one fold. Choosing the best of many runs on the same folds also picks luck.
10. **Performance dropped after deployment. What do you do?** First check the data (new routes, strange numbers, unknown codes), then real against predicted failures, then roll back if the last change is the cause, or retrain if the factory changed.
11. **Why do the usual drift limits not work here?** The product mix changes all the time: PSI above 0.25 holds for more than 100 columns in every normal batch.
12. **How much does retraining help?** Most of the gain is one episode, the S24 burst. After it, about 3 points. It also needs results quickly. On the final test (week 8) it gained nothing.

## 5. To do and record (yours)

- **Look at the runs:** `uv run python src/runs.py`, open `http://127.0.0.1:5000`, choose "rolling folds", mark the three runs and press Compare.
- **Add one run of your own:** `uv run python scripts/experiments/fold_run.py --name "my run" --set xgboost.learning_rate=0.02`. Say beforehand what you expect.
- **Practise a rollback:** train, promote (with `--parts`, see section 8), restart the service, look at `/health`, roll back, restart, look again.
- **Interview, aloud, about 2 minutes each:** "How do you decide to ship a new model, and how do you roll back?" and "Performance dropped after deployment. What do you do?"
- **Google Sheet:** mark 8d.1 to 8d.3 as done and remove 8d.4.

## 6. Things that went wrong or surprised us

- The guess before the replay was wrong: a fixed schedule does not clearly beat retraining on a warning. But the warning was lucky once, and without that its cost is 79.2%.
- Healthy models differ a lot. One new model shared only 36% of the riskiest parts with the model one batch earlier. A strict limit would have stopped it.
- The plan wanted a new model to beat the old one before it is used. Our own replay argued against it, so the rule was changed.
- MLflow reports its use to its makers by default. It is switched off in our code, and a test checks that.

## 7. Open items and caveats

- **None of this is a fresh test.** The monitor limits, the replay and the promotion limits were all made on the train and valid period, partly after a first look at the same batches.
- **The registry is one file on one computer.** Two people changing it at the same time could lose a change.
- **The service needs a restart** to use another model.
- **Older experiments are not in the list of runs.** Their results are in `docs/results/`. Only `src/train.py` and `fold_run.py` add runs.
- **A training run in the list has no quality score**, because no parts with known results are left over at that point. Use `fold_run.py` for that.
- **The page of runs was checked by a script**, which read the three runs through it. Nobody has clicked through it yet.
- **No runbook.** The commands are in [architecture.md](../architecture.md) and the end-to-end test runs them, but nobody else has followed them from a fresh clone.
- Our test split was not read.

## 8. Rebuild from scratch

```
uv sync
uv run pytest
uv run python src/train.py                                         # saves a model and adds a run
uv run python src/registry.py promote part_failure_xgb/<version> --reason "new model" --parts data/parquet/test_numeric.parquet data/parquet/test_categorical.parquet
uv run python src/api.py                                           # serves the model in use; keeps running, so use a second terminal
uv run python scripts/experiments/fold_run.py --name "my run"      # 1 to 3 minutes
uv run python src/runs.py                                          # the list of runs; also keeps running
uv run python scripts/experiments/replay.py                        # about 17 minutes
uv run python scripts/experiments/promotion_check.py               # needs the replay
uv run python scripts/experiments/monitoring_check.py              # about 4 minutes
```

`--parts` compares the new model with the one in use. Only the very first promotion works without it.

## 9. Ready for the final test (week 8) if

- You can answer section 4 aloud, and both interview answers are recorded.
- You did one promotion and one rollback yourself.
- The NVIDIA comparison (7.4) has a go or no-go. The final test is run once, so everything that could change the model comes before it. (Both done: no-go on 26 Dec, final test on 27 Dec 2026.)

# Week 5 review

Use this to check week 5 yourself: what exists, what the numbers are, what you should be able to explain without notes, and what is still open. Plan reference: week 5 in [plan.md](../plan.md). The project part is done; the DuckDB window-function drill, the interview answer and the plan materials are yours.

**Later results (weeks 6 and 7):** on four time blocks, the 13 categorical columns helped (6.2) and so did the 702 raw columns once the tree settings were changed (7.1), so "the route and not much else" is no longer the full answer. Timing no longer hurt, but still did not pass the rule. See the [week 6](week6_review.md) and [week 7](week7_review.md) reviews.

## 1. The "done when" check

The plan says: one command rebuilds the feature table, and the ablation table shows which feature families help.

- **One command rebuilds the feature table:** done. `uv run python src/build.py` rebuilds every Parquet file in dependency order, now including `path_features` (`--list` shows the steps: 8 at the time, 13 today). The model-ready table itself is assembled in memory by [src/research/extra_features.py](../../src/research/extra_features.py) and [feature_ablation.py](../../scripts/experiments/feature_ablation.py), not stored.
- **Ablation table shows which families help:** done, with an honest answer: none beyond the route. Table: [feature_ablation.md](../results/feature_ablation.md).

## 2. Deliverables

| Plan deliverable | Where | Check |
|---|---|---|
| Feature pipeline script | [make_path_features.py](../../scripts/features/make_path_features.py), [make_date_features.py](../../scripts/features/make_date_features.py), helpers in [src/research/extra_features.py](../../src/research/extra_features.py) | First and last timestamp, total time, time per line, visited-station code |
| Ablation table | [feature_ablation.md](../results/feature_ablation.md), from [feature_ablation.py](../../scripts/experiments/feature_ablation.py) | 21 configurations, 3 seeds, paired bootstrap |
| Reason for each family | The log in [PROGRESS.md](../../PROGRESS.md) (the plan names `DECISIONS.md`; the repo uses PROGRESS.md) | Section 3 below |
| DuckDB window-function drill | **Not done. Yours to do.** | Section 5 |
| Interview answer | **Not done. Yours to do.** | Section 5 |

Tests: [tests/test_extra_features.py](../../tests/test_extra_features.py) covers the new helpers (41 tests in total, all pass).

## 3. Key numbers

Setup: XGBoost on the 10% sample of train passes plus all failures (75,325 parts), `scale_pos_weight` 13.5, `subsample` and `colsample_bytree` 0.8 so the three seeds differ (default XGBoost ignores the seed). Scored on all 236,643 valid parts (728 failures, prevalence 0.308%). Test is not used.

The seven families:

| Family | Columns | What it is |
|---|---|---|
| flag | 1 | visits `L3_S32`, no measurement at `L3_S33` |
| counts | 51 | route counts per station |
| raw | 702 | numeric columns kept by the train-only rule |
| timing | 105 | duration, per-station offset and dwell |
| linetime | 5 | time on each line, number of stations visited |
| path | 1 (categorical) | visited-station code; 545 paths seen at least 100 times in train, the rest pooled |
| nacols | 702 | 0/1 flag for "value missing" on each raw column |

Results (PR-AUC on valid, bootstrap on the average of the three seeds):

| Question | Result |
|---|---|
| Leave one out: does removing a family hurt? | No family: every 95% interval of "full minus without" contains 0. Largest are path +0.0029 and missing flags -0.0046 (removing them scores slightly higher). |
| Add one to the route-only base (flag + counts, 0.0503)? | None improves it. Raw -0.0087, linetime -0.0025, path -0.0019, missing flags -0.0037 (intervals contain 0). Timing -0.0119, interval -0.0230 to -0.0035: it hurts. |
| Which family is best alone? | counts 0.0483, then missing flags 0.0457, raw 0.0373, timing 0.0355, linetime 0.0279, flag 0.0278, path 0.0141. |
| Recall at 1% alerts | 0.19 to 0.21 for nearly every set with counts or the flag; path alone 0.06. |
| Seed spread | sd up to 0.005, as large as most differences. |

Path features, descriptive (before any model): 7,927 distinct paths. Parts on rare paths fail more often (train 2.17% against 0.64%, valid 1.17% against 0.26%, test 0.91% against 0.35%). Two common train paths fail at 45% and 48% (157 and 195 parts), probably overlapping the flagged route. Coverage of the 545 common paths: 94.3% of train and valid parts, 90.1% of test parts.

Decision per family:

| Family | Decision | Reason |
|---|---|---|
| flag, counts | keep | carry the route signal; best alone and in the base |
| raw | optional | weak `L1_S24` signal found in weeks 3 and 4, no measurable gain here |
| timing | drop | hurts when added to the base; week 3 found no gain either |
| linetime, path | keep out | no gain; path coverage falls over time |
| nacols | drop | redundant for XGBoost (it already uses missingness), no gain |

## 4. Be able to explain, without notes

1. **What is a path feature and why might it matter?** The set of stations a part visited, as a 52-character 0/1 code. Parts with the same code took the same route. A route can carry signal that no measurement shows, and the flagged route here is exactly that.
2. **How do you build time per line and total time?** Last minus first timestamp over the date columns of the line (or of the whole part). Absolute time is not a feature: the test split lies in the future, so a model keyed on it cannot carry over.
3. **Why bucket rare paths inside train only?** The list of common paths is a fitted choice. If it were made on all data, valid and test would influence which paths exist. Rare and unseen paths share one level.
4. **What does the ablation answer?** Both directions: does the full set lose when a family is removed, and does the route-only base gain when a family is added. Both are needed because families overlap (counts and flag, raw and missing flags).
5. **Why average the three seeds before the bootstrap?** The bootstrap resamples parts, not seeds. Averaging the seeds' scores gives one score per part, which the paired bootstrap can resample. The average is a small ensemble, so its PR-AUC (0.0451 for the full set) is higher than the mean of single runs (0.0427); compare only within a table.
6. **Why does adding timing hurt?** Not known. A guess is that 105 mostly noisy columns give the trees more chances to fit noise in the training parts; this was not tested. Do not claim a cause. With the later settings (week 7) timing no longer hurt.
7. **Why are missing flags redundant for XGBoost?** It learns a default direction for missing values at every split, so it already sees "missing" as a signal. A logistic model needs the flag explicitly.
8. **What would you say to "which feature family is best"?** Route counts and the flag; everything else is within noise on 728 valid failures, and one family (timing) is probably harmful.

## 5. To record and write

- **DuckDB drill (yours):** for each part compute the first and last timestamp and the time between stations with window functions, then check against pandas on a sample.
- **Interview:** "How do you approach feature engineering on a new dataset with anonymized features?" About 3 minutes. Include grouping columns by line and station, counts and missingness as features, timing without absolute time, the fit-on-train rule, ablation by family with intervals, and the result that the route mattered and most families did not.
- **Plan materials, not ticked:** the plan's theory and resources for week 5. Tick them in the sheet when you have read them.

## 6. Things that went wrong or surprised us

- Most families did nothing. The extra features from weeks 3 and 5 do not improve on the route counts.
- Adding timing to the base is the only clear change, and it is negative.
- Seeds matter once subsampling is on: the sd between seeds (up to 0.005) is as large as most differences between families.
- Path coverage falls from 94% to 90% between valid and test, so a path feature ages.
- `path_code` is a string, so it lives in `path_features.parquet`, not in `date_features.parquet`; `timing_baselines.py` reads every column of the latter.

## 7. Open items and caveats

- Valid only, 728 failures, one split. Test was deliberately not used; it has already been read twice.
- The bootstrap does not capture drift between periods.
- XGBoost settings are not tuned (week 8), so a family could look different with tuned depth.
- The path family is one categorical with 545 levels; target encoding was tried in weeks 6 and 7 (no lasting gain), embeddings were not.
- The two high-failure common paths (45% to 48%) were not checked against the flagged route.
- The deployment point is still undecided: the route flag and the path code are only known after the part has passed those stations. Decided in week 6: the prediction is made at the final check, when all stations are known ([roadmap](../roadmap.md)).
- Hours in the Google Sheet are yours to update. The plan dates were restarted on 10 Dec 2026, so week 5 starts on 7 Jan 2027 in the plan.

## 8. Rebuild from scratch

```
uv sync
uv run python src/build.py --only path_features
uv run python scripts/experiments/feature_ablation.py   # a few minutes
uv run pytest
```

This needs the week 1 to 3 files (Parquet, `split.parquet`, `station_counts.parquet`, `date_features.parquet`, `selected_columns.csv`). See [week3_review.md](week3_review.md).

## 9. Ready for week 6 if

- You can answer section 4 aloud and the interview recording is done.
- You can say which families were tested, how, and why the answer is "the route and not much else".
- You can say why timing was dropped and why the path code was kept out.

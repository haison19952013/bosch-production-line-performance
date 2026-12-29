# Week 6 review

Use this to check week 6 yourself: what exists, what the numbers are, what you should be able to explain without notes, and what is still open. Plan reference: week 6 in [plan.md](../plan.md). The project part is done. The leakage lab, the interview answer, the Backblaze download and the plan materials are yours.

Do the [leakage lab](../../exercises/leakage/README.md) before you read sections 3 and 4, because they give away some of its answers.

## 1. The "done when" check

| The plan says | Status |
|---|---|
| The same model under at least three split schemes, difference quantified | Done with four: random, stratified, single cut, rolling |
| Selection-leakage inflation measured | Done. None at full scale; with 200 failures the pooled score rises, driven by one block |
| The `Id`-neighbour model inflates far more under a random split, or the report says it did not | It does: 1.67x against 1.23x for the working model |
| The submission file passes the format check | Done. All three files have 1,183,748 rows, the same Ids as the sample file, and only 0 and 1 |
| A baseline table on the folds, categorical columns kept or dropped by the keep rule | Done. 13 columns kept |

## 2. Deliverables

| Subtask | Where | Check |
|---|---|---|
| 6.1 Rolling folds and test guard | [src/splits.py](../../src/splits.py), [fold_baseline.md](../results/fold_baseline.md) | 4 blocks, 3,500 failures, `assert_no_test` |
| 6.2 Categorical columns | [src/features/tables.py](../../src/features/tables.py), [categorical_folds.md](../results/categorical_folds.md) | Levels fitted per fold |
| 6.3 Neighbour benchmark | [src/research/neighbours.py](../../src/research/neighbours.py), [neighbour_benchmark.md](../results/neighbour_benchmark.md), [neighbour_copies.md](../results/neighbour_copies.md) | Benchmark only, risk 11 in [leakage_risks.md](../data/leakage_risks.md) |
| 6.4 Validation report | [validation_report.md](../validation_report.md) | Split schemes, selection leakage, leaked encoding |
| 6.5 Kaggle submission files | `data/submissions/` (git-ignored), [kaggle_submission.md](../results/kaggle_submission.md) | Uploaded by you, scores in section 3 |
| Leakage lab | **Not done. Yours to do.** Guide in [exercises/leakage/](../../exercises/leakage/README.md) | Section 5 |
| Interview answer | **Not done. Yours to do.** | Section 5 |

57 tests pass.

## 3. Key numbers

Models: **S** is the working model of that week (route flag, 51 route counts, 13 categorical columns; the 702 raw columns came back in week 7, and today it is called the XGBoost model). **N** is S plus the `Id`-neighbour features, a benchmark that must never be used in production.

On the rolling folds (567,917 parts, 3,500 failures, prevalence 0.616%):

| Model | PR-AUC | Recall at 1% alerts | Recall at 3% alerts | MCC, cost rule | Cost against flagging nothing |
|---|---|---|---|---|---|
| Flag and counts only | 0.0462 | 0.159 | not reported | not reported | not reported |
| S | 0.0608 | 0.162 | 0.188 | 0.112 | 87.1% |
| N | 0.1810 | 0.261 | 0.489 | 0.214 | 58.9% |

| Question | Result |
|---|---|
| Do the categorical columns help? | +0.0146 PR-AUC (interval +0.0105 to +0.0196), better in 4 of 4 blocks. Kept. |
| Do the 702 raw columns help? | -0.0015 (interval -0.0073 to +0.0048), better in 2 of 4 blocks. Dropped. **Reversed in 7.1:** under a better training setting they help ([raw_columns_retest.md](../results/raw_columns_retest.md)). |
| How much does a random split overstate? | S 1.23x, N 1.67x (ratio of lifts against rolling) |
| Is the failure rate stable? | No: 0.91%, 0.89%, 0.31% and 0.35% in the four blocks |

Kaggle MCC (late submissions, private and public):

| File | Predicted | Private | Public |
|---|---|---|---|
| S, cost rule | about 0.14 | 0.151 | 0.141 |
| S, MCC-best threshold | higher than the cost rule | 0.190 | 0.175 |
| N, cost rule | about 0.26 | 0.237 | 0.244 |

**Added during this review: the honest route encoding is a candidate feature.** The report built an out-of-fold failure rate per route only as the honest twin of a leak. It was never tested as a feature. Against S it gives +0.0077 PR-AUC (interval +0.0045 to +0.0109) and is not worse in 3 of 4 blocks, so it passes the keep rule ([selection_leakage.md](../results/selection_leakage.md)). It is not in S yet, for three reasons:

- Recall at 1% and 3% alerts does not improve (0.161 and 0.187, against 0.162 and 0.188).
- It was noticed after the results were seen, on the same folds.
- The gain is close to the 0.006 that a change of row order alone can cause.

Subtask 7.1 retested it with the final training settings: no gain (-0.0005), so it stays out ([training_regime.md](../results/training_regime.md)).

## 4. Be able to explain, without notes

1. **Why rolling folds and not one time cut?** The failure rate and the score change over time. S scores between 0.047 and 0.101 depending on the block, so one cut can mislead by a factor of two.
2. **What is the purge?** A training part counts only if its last timestamp is earlier than the block start minus 4.49, the median time on the line of the train and valid parts (3.70 over all parts). Otherwise its label would not exist yet when the block starts.
3. **Why does a random split overstate N more than S?** N uses record copies. A random split puts copies of one record on both sides.
4. **Why is the single-cut lift of 22.9 not a better model?** Lift divides by prevalence, and the valid split has half the prevalence of the other schemes. Recall and MCC are close to the other schemes.
5. **How do you know the `Id` signal is a leak?** The pairs share 99.7% of their numeric values, against 38% for controls. In 37% to 62% of the pairs, the later record has timestamps after the earlier part's last one, so it cannot exist at scoring time. Shuffling the Ids inside each start time removes the gain.
6. **Why did selection leakage not show on Bosch at first?** The likely reason: thousands of failures and only 702 candidate columns leave little room for luck. With 200 failures the leaky choice scored higher (0.0118 against 0.0088), but only in 2 of 4 blocks and mostly because of one. So it is a sign of the effect, not proof.
7. **Why did importance not reveal the leaked encoding?** It took only 3% to 4% of the gain while raising PR-AUC by 62%. One dominant feature is a sign to look for, not a reliable test.
8. **Why is leave-one-out encoding a trap?** For parts on the same route, the value is lower exactly when the part's own label is 1. The model learns that in reverse. Use out-of-fold encoding.
9. **Why did Kaggle match the random split?** Kaggle's test parts are mixed in time with the training parts. A plant scores future parts, so the rolling folds are the guide for production.
10. **Is the model good?** No, not yet. At 3% alerts it finds 19% of the failures, and the cost rule saves 13% of the cost of flagging nothing. Most failures lie outside the flagged route, where the model has little signal.

## 5. To do and record (yours)

- **Leakage lab:** the three exercises in [exercises/leakage/](../../exercises/leakage/README.md), about 5 hours. They cover the plan's practice item: selection leakage, and a leak you add and detect.
- **Interview, aloud, about 2 minutes:** "How do you detect data leakage?" Suggested order: a score that is too good, an availability check per feature, a control that breaks only the suspected mechanism, then random against time-ordered splits. Use the record copies as the example.
- **Backblaze:** check the size of one quarter on the download page first, then download it in the background.
- **Plan materials:** the scikit-learn pages on `TimeSeriesSplit`, `StratifiedGroupKFold` and common pitfalls. Tick them in the sheet when read.
- **Google Sheet:** mark week 6, and copy over the revised plan from week 6 onward.

## 6. Things that went wrong or surprised us

- The textbook selection-leakage effect did not appear at full scale. The leaky choice even scored lower.
- The first honest encoding used leave-one-out and scored worse than no feature (0.0194).
- The `Id` signal looked like a strong production signal until the copies were compared value by value.
- The route flag alone beats the week 4 model in block 1. The raw columns hurt there.
- The honest encoding was reported without being tested as a candidate. This review found that.

## 7. Open items and caveats

- The Kaggle files come from a provisional model. Week 8 made new ones with the final settings ([v3](../results/kaggle_submission_v3.md), [v4](../results/kaggle_submission_v4.md)).
- The intervals resample parts and do not capture drift between periods. Read the per-block spread next to them.
- The first look at `L3_S32_F3854` used train and valid labels, so only the 13-column result counts as an honest choice.
- Why the record copies exist is not proven. A retest or rework log is the most likely reading.
- Our test split was viewed in weeks 2 to 4. Week 6 did not read it.

## 8. Rebuild from scratch

```
uv sync
uv run python src/build.py                                   # skips files that exist
uv run python scripts/experiments/fold_baseline.py
uv run python scripts/experiments/categorical_folds.py
uv run python scripts/experiments/neighbour_benchmark.py
uv run python scripts/experiments/neighbour_copies.py
uv run python scripts/experiments/split_comparison.py
uv run python scripts/experiments/selection_leakage.py
uv run python scripts/experiments/kaggle_submission.py
uv run pytest
```

`src/build.py` needs the raw CSV files converted first (`--from-csv`).

## 9. Ready for week 7 if

- You can answer section 4 aloud, and the interview answer is recorded.
- You can say which number you would quote for the model, and from which split.
- You can explain why N scores better on Kaggle and is still useless in a plant.

# Leakage risks

Leakage is any way information that would not exist at prediction time reaches training or evaluation. It inflates validation scores while real performance stays low. Two questions for every feature, split and preprocessing step:

1. Would this value exist when the part has to be scored?
2. Was it computed using any label, or any data from after that moment, or from outside the training split?

Status: **open** (not yet guarded), **guarded** (a test or rule exists), **to verify** (depends on a fact we have not checked). Update this table as the project goes.

| # | Risk | Where it bites | Guard | Week | Status |
|---|---|---|---|---|---|
| 1 | Columns chosen on all the data | Feature selection | Select inside the training split only | 3, 6 | guarded: every selection is fit per fold; inflation measured in docs/validation_report.md |
| 2 | Sampling before the split | The 10% working dataset | Score only on the full unsampled holdout | 2 | open |
| 3 | Time information mixed across the split | Random or stratified CV | Time-ordered split | 6 | guarded: rolling time-ordered folds; random-split inflation measured in docs/validation_report.md |
| 4 | `Id` or row order used as a signal | Any feature or split based on `Id` | Check `Id` against the date file; never use `Id` as a feature | 3 | guarded (Id checked) |
| 5 | Features built from neighbouring parts | Rolling or "previous parts" features | Use only parts earlier in time, from the training side | 5 | open |
| 6 | Path or station features that exist because of the failure | Station visit flags, path code | Check failure rate by station and path; ablate | 5 | to verify |
| 7 | Preprocessing fitted on all data | Imputation, scaling, encoding, binning | Fit inside the training split only | 3 | guarded: levels and encodings are fit per fold (out-of-fold when labels are used) |
| 8 | Threshold tuned on the test set | Threshold choice | Choose on validation, report on test | 4 | open |
| 9 | Hyperparameter search on the test set | Optuna | Search on a time-based validation split, evaluate once on the final holdout | 8 | open |
| 10 | Duplicate or near-duplicate parts across splits | Random splits | Time split; check `Id` uniqueness (done: no duplicates) | 6 | guarded |
| 11 | Record copies under consecutive `Id`s | Any feature built from the `Id` gap to the next part in time, or a random split | Never use Id-neighbour features in the working model; keep them as a labelled benchmark; time split keeps copies on one side | 6 | confirmed in repo code 2026-12-20; cause unproven |

## 1. Columns chosen on all the data

**How it happens here:** keep the 100 numeric columns most correlated with `Response`, computed over all 1.18 million parts, then validate on a slice of those parts. The selection has already seen the validation labels, so scores rise even though the model never trained on them.

**Guard:** every selection step (fill-rate cutoffs, correlation, importance) runs on the training split only, and the same columns are then applied to validation and test. Week 6 has a lab that measures how much this inflates the score.

## 2. Sampling before the split

**How it happens here:** the working dataset keeps all 6,879 failures and 9.97% of passes, so the failure rate is 5.54%, not 0.58%. Splitting that sample and scoring on its test part gives metrics that do not describe production: precision is far too high and probabilities are inflated.

**Guard:** the sample is for training iteration only. Scores come from the full holdout (`train_numeric.parquet`) with the true prevalence. Decided in [PROGRESS.md](../../PROGRESS.md).

## 3. Time information mixed across the split

**How it happens here:** parts produced close together share batches, tool states and material, and so share failure causes. A random split puts near neighbours on both sides, so the model recognises a time period, not a failure pattern.

**Guard:** the holdout is later in time than the training data. Needs the date file to define time. Week 6 quantifies the drop between random, stratified and time-ordered splits.

## 4. `Id` or row order used as a signal

**How it happens here:** the data may be ordered by `Id` in a way that correlates with production time or with failures. A model or a split that uses `Id` or row position would learn that order. Checked against the date file: `Id` does **not** follow production time (Spearman correlation with each part's first timestamp is 0.002, and the mean first timestamp is flat across Id deciles). So `Id` carries no time signal, and an `Id`-based split would be a random split in disguise, which is the mixing described in risk 3.

**Guard:** never use `Id` as a feature, and never split by `Id` or row order. Define splits from timestamps (`t_min` per part, from `scripts/data/check_date.py`).

## 5. Features built from neighbouring parts

**How it happens here:** a "failure rate of the previous 100 parts" or a rolling statistic across parts uses other parts' labels. Even without labels, a statistic computed across a window that includes later parts leaks the future.

**Guard:** features describe one part only, or use strictly earlier parts from the training side. Prefer features that need no other part. Review each feature family before adding it.

## 6. Path or station features that exist because of the failure

**How it happens here:** some stations may only be visited after a failed check, for example a rework or reprocessing step. The paper reports station 32 with very few parts and a 4.7% failure rate against about 0.6% elsewhere, and suggests a reprocessing step. If a part reaches such a station because it already failed, "visited station 32" encodes the answer. This is a claim from a secondary source, not checked here.

**Guard:** compute failure rate by station and by path on training data. Treat a station with a very high rate and few parts with suspicion. Compare timestamps: a station visited after the final check cannot be used. Ablate it and record the result.

## 7. Preprocessing fitted on all data

**How it happens here:** imputation values, scaling, encodings of path codes and binning computed over all parts use validation information. Tree models need little preprocessing, but missingness flags and any fitted statistic still count.

**Guard:** fit on the training split only, and apply the fitted object to the rest.

## 8. Threshold tuned on the test set

**How it happens here:** MCC depends on the threshold, so it is easy to pick the best threshold on the very data we report. That gives an optimistic MCC.

**Guard:** choose the threshold on validation by cost or by maximum MCC, and report the result on the test split.

## 9. Hyperparameter search on the test set

**How it happens here:** repeated tuning against one holdout slowly fits it. Optuna can try hundreds of settings.

**Guard:** tune on a time-based validation split with early stopping, then evaluate once on the final later-in-time holdout. Report bootstrap intervals.

## 10. Duplicate or near-duplicate parts across splits

`Id` is unique in the training file (1,183,747 parts, no duplicates) **[V]**. Near-duplicates (same route, same batch) are handled by the time split in risk 3.

## 11. Record copies under consecutive `Id`s

Found 2026-12-20 (see [../roadmap.md](../roadmap.md) and [PROGRESS.md](../../PROGRESS.md)). Sort parts by first timestamp, then `Id`. A part whose next part has an `Id` at most 3 higher fails at 7.99% in train and 6.02% in valid, against 0.44% and 0.18% for the rest, and holds about 42% of the failures (replicated twice; no label is used to build the flag). With the unlabelled Kaggle test parts added, the reach rises to about 75%.

**What the pairs are (advisor probe, train split):** not two physical parts. Close-`Id` partners share 99.7% of their numeric values and 99.6% of their timestamps; far-`Id` controls with the same start time share 38% and about 55%. The signal runs one way: the earlier record fails at 8.7%, the later at 0.73%. In 38% to 62% of pairs the later record has timestamps after the earlier part's final check, so it cannot be known at that moment. Shuffling `Id`s inside each start-time group removes the signal. A rework or retest log is the most plausible reading, not proven.

**Consequences:** this is probably what made Kaggle scores high (a random `Id` split puts copies on both sides). A model using it scores well on valid (PR-AUC 0.051 to about 0.2 in a probe) but is not a production signal. Risk 4 stays: never use `Id` as a feature in the working model. The neighbour model is kept only as a labelled benchmark and as the worked leakage example for week 6.

**Copies inside an allowed feature (found 2026-12-22):** a measurement at L3_S38 almost always marks the later copy: 98.8% of the S38 records on the flagged route and 93.1% of the others ([s38_copies.md](../results/s38_copies.md)). S38 is the record's own last measurement, so it is known at that record's final check and is not leakage from the future. Still, part of what the model gains from it (0.0189 PR-AUC with the week 8.1 settings, 0.0134 before) is recognizing repeat records. Report the final score with and without the four S38 columns.

**Guard:** time split (copies share a start time and stay on one side); no Id-gap or copy feature in the working model; any benchmark that uses them is labelled `dataset_conditional` and never served by default. **Status:** the copies and the signal are confirmed in repo code ([neighbour_copies.md](../results/neighbour_copies.md), [neighbour_benchmark.md](../results/neighbour_benchmark.md)); why they exist is unproven and a data owner could settle it.

## Detecting leakage after the fact

Warning signs: one dominant feature, a score that is too good for a hard problem, and a large drop under a time-ordered split. Checks: shuffled-label test (the score should fall to chance), feature availability audit, and comparing random against time-ordered scores.

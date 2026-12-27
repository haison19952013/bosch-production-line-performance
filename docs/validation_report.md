# Validation report (week 6)

Written for you, as the week 6 deliverable. Numbers come from the generated reports in [results/](results/); regenerate them with the scripts named at the top of each. Everything here uses train and valid parts only; the project's own test split was not read.

## 1. What this report answers

1. How much does a random split overstate the model compared with a time-ordered one? (section 2)
2. How much does choosing columns on all the data inflate a score? (section 3)
3. What does a leak look like, and how is it found? (sections 4 and 5)
4. What would a Kaggle submission score, and why is that number the wrong guide to production? (section 6)

## 2. The same model under four split schemes

Source: [results/split_comparison.md](results/split_comparison.md). Pool: 946,549 train and valid parts, 5,913 failures. **The XGBoost model** is the part-only model (route flag, 51 route counts, 13 categorical columns). **The neighbour model** adds the `Id`-neighbour features (leakage risk 11), a dataset-conditional benchmark.

| Scheme | Model | Prevalence | Lift (PR-AUC / prevalence) | Recall at 3% alerts | MCC at the cost rule | Cost vs flagging nothing |
|---|---|---|---|---|---|---|
| random | XGBoost model | 0.625% | 12.1 | 0.196 | 0.137 | 86.3% |
| random | neighbour model | 0.625% | 49.0 | 0.601 | 0.255 | 41.4% |
| stratified | XGBoost model | 0.625% | 11.8 | 0.200 | 0.139 | 86.0% |
| stratified | neighbour model | 0.625% | 48.1 | 0.608 | 0.255 | 41.3% |
| single cut (train, then valid) | XGBoost model | 0.308% | 22.9 | 0.217 | 0.135 | 84.1% |
| single cut | neighbour model | 0.308% | 65.2 | 0.629 | 0.195 | 55.6% |
| rolling (4 blocks) | XGBoost model | 0.616% | 9.9 | 0.188 | 0.112 | 87.1% |
| rolling | neighbour model | 0.616% | 29.4 | 0.489 | 0.214 | 58.9% |

- **Random and stratified give the same answer**, as they should: with 0.6% prevalence a random split already keeps the failure share close to equal.
- **A random split overstates the part-only model modestly** (lift 12.1 against 9.9, a factor of 1.23; MCC 0.137 against 0.112). It overstates the neighbour model much more (lift 49.0 against 29.4, a factor of 1.67; cost 41% against 59% of flagging nothing), because copies of a record land on both sides of a random split.
- **Do not read the single-cut lift** (22.9) as a better model: lift is PR-AUC divided by prevalence, and valid has half the prevalence of the other schemes, which inflates the ratio. Use recall and MCC across schemes: the single cut is close to rolling for the XGBoost model.
- **Rolling folds are the reference** because they are later in time than their training data and have 3,500 evaluation failures. Per-block PR-AUC of the XGBoost model ranges from 0.047 to 0.101, so one cut can mislead by a factor of two ([results/fold_baseline.md](results/fold_baseline.md)).
- **Why the neighbour model is inflated even in the rolling folds:** its features come from the `Id` adjacency of copies, which no scoring-time process has. The time split keeps copies of a record on one side (they share a start time), but the feature itself is the leak; see [results/neighbour_benchmark.md](results/neighbour_benchmark.md): shuffling `Id`s inside each start time removes the whole gain (PR-AUC +0.0031, interval -0.0016 to +0.0071).

## 3. Selection leakage: choosing columns on all the data

Source: [results/selection_leakage.md](results/selection_leakage.md), part A. The 50 raw columns with the largest univariate |AUC - 0.5|, chosen either inside the training parts or with the evaluation block's labels too; the model and training data are identical.

| Regime | Chosen inside | Chosen with evaluation labels | Recall at 3% alerts |
|---|---|---|---|
| all training failures (about 2,400 to 5,400) | PR-AUC 0.0294 | 0.0232 | 0.072 against 0.077 |
| 200 training failures | 0.0088 | 0.0118 | 0.061 against 0.110 |

- **At full Bosch scale the inflation is not measurable** (the leaky selection even scored lower): with thousands of failures and 702 candidate columns, a univariate screen picks mostly the same columns either way (18 to 42 of 50 shared) and the model learns from the training rows regardless. Report this as measured, not as the textbook example.
- **With few failures it appears** (PR-AUC +34%, recall at 3% alerts +80%, driven by one block), as theory says: selection bias grows with the number of candidate columns and shrinks with the number of failures. The risk is real for any small-failure problem, and cheap to avoid: fit every selection inside the training split. Every selection in this project does (leakage risks 1 and 7).
- All of these models use the 50 columns alone and score low; this is a statement about selection, not about the raw columns' value.

## 4. A leaked target encoding

Source: [results/selection_leakage.md](results/selection_leakage.md), part B. The failure rate of a part's route (its visited-station code):

| Feature | Pooled PR-AUC | Recall at 3% alerts |
|---|---|---|
| none (the XGBoost model) | 0.0608 | 0.188 |
| route failure rate from all pool labels, the part itself included | 0.0984 | 0.221 |
| the same, from the fold's training parts only, out-of-fold in training | 0.0684 | 0.187 |

- **The leak gives +62% PR-AUC in every block**; the honest version gives +12%.
- **The honest version is a candidate feature.** Against the XGBoost model it gives +0.0077 PR-AUC (interval +0.0045 to +0.0109) and is not worse in 3 of 4 blocks, so it passes the keep rule. Recall at 1% and 3% alerts does not improve, and it was noticed after the results were seen, so week 7.1 retested it: under a better training setting the gain disappears (-0.0005, interval -0.0024 to +0.0019), and it stays out ([results/training_regime.md](results/training_regime.md)).
- **Importance did not reveal it:** the leaky feature took only 3% to 4% of the XGBoost gain. "One dominant feature" is a sign to look for, not a reliable detector.
- **What does reveal it:** an availability audit (would this value exist at scoring time? no, it uses the part's own label), and rebuilding it with only data from before the block, after which most of the jump disappears.
- **A trap on the way:** the first honest version used leave-one-out encoding, which scored worse than no feature at all. A leave-one-out value is lower exactly when the part's own label is 1, so the model learns the reverse of the truth. Use out-of-fold encoding.

## 5. The real leak in this data: record copies under consecutive `Id`s

Sources: [results/neighbour_copies.md](results/neighbour_copies.md), [results/neighbour_benchmark.md](results/neighbour_benchmark.md), [data/leakage_risks.md](data/leakage_risks.md) risk 11.

- A part whose next neighbour in (start time, `Id`) order has an `Id` 1 to 3 higher fails at 7.99% in train and 6.02% in valid, against 0.44% and 0.18% for the rest, and holds 42% of the failures (77% once the unlabelled Kaggle test parts fill the `Id` gaps).
- The two records are copies: 99.7% of shared numeric values and 99.6% of timestamps are equal (controls: 38% and 41%); the earlier record fails at 7.99% and the later at 1.17%; in 37% to 62% of pairs the later record has timestamps after the earlier part's last one, so it cannot exist when that part is scored.
- Detection recipe, in the order it was used: a feature that is too good; an audit of when the value comes into existence; a control that breaks only the suspected mechanism (shuffle `Id`s inside each start time: the gain vanishes); then the same feature scored under random and time-ordered splits.
- Why the copies exist is unproven; a retest or rework log is the most plausible reading. A data owner could confirm it.

## 6. What a Kaggle submission would score

Source: [results/kaggle_submission.md](results/kaggle_submission.md). Kaggle's test parts are interleaved in time with the training parts, so its score is closest to a random split of the labelled data (section 2, random rows), not to the rolling folds.

- **The XGBoost model (part-only):** expect MCC about 0.14 at the cost rule from the random rows. The MCC-best threshold file should do better on MCC.
- **Neighbour model:** expect about 0.26 at the cost rule. It would beat the XGBoost model on Kaggle and be worthless in a plant, which is the point of section 5.
- The returned Kaggle score is an external check only and must never drive a model choice.

**What Kaggle returned** (late submissions, uploaded by you on 20 Dec 2026; private and public MCC):

| File | Predicted | Private | Public |
|---|---|---|---|
| `submission_S_rule.csv` | about 0.14 | 0.15111 | 0.14092 |
| `submission_S_mcc.csv` | above S_rule | 0.18999 | 0.17546 |
| `submission_N_dataset_conditional.csv` | about 0.26 | 0.23666 | 0.24442 |

The random-split estimates were close (XGBoost model with the cost rule 0.14 against 0.151; neighbour model 0.26 against 0.237), so a random split of the labelled data is the right guide to Kaggle's interleaved split, and the time-ordered folds are the right guide to later production. The MCC-best threshold added about 0.04 over the cost rule for the same model. The neighbour model beats the XGBoost model by 0.09 to 0.10 because of the record copies (section 5), which a plant would not have at scoring time. The best Kaggle scores (about 0.5, from memory and unverified) are far above all three, which fits their authors using many more copy-based features than the five gap features used here.

**Update 22 Dec 2026 (week 7.1):** the retuned XGBoost model with the 702 raw columns scored 0.22167 private and 0.21348 public with the cost rule, and 0.22150 and 0.21221 with the MCC threshold. Random folds predicted about 0.235 ([results/kaggle_submission_v2.md](results/kaggle_submission_v2.md)). The tables in this report describe the week 6 version of the XGBoost model.

**Update 25 Dec 2026 (week 8.1):** The XGBoost model with the searched settings scored 0.24813 private and 0.23561 public with the MCC threshold, and 0.21217 and 0.20379 with the cost rule. Random folds predicted 0.259 and 0.216 ([results/kaggle_submission_v3.md](results/kaggle_submission_v3.md)). The MCC file is the best so far for the XGBoost model and about level with the neighbour model (higher private, lower public), without using record copies.

## 7. What this means for the project

- Judge every model on the rolling folds, never on a random split, and always with the prevalence next to the number.
- Fit everything inside the training window of the fold (columns, levels, encodings); out-of-fold when an encoding uses labels.
- Keep the `Id`-neighbour model as a labelled benchmark; the working model stays the XGBoost model.

## 8. Limits

- One dataset, one period; 3,500 evaluation failures in the rolling folds, 728 in the single cut.
- The selection demonstration uses a univariate screen on raw columns that carry little signal; a different screen or more candidate columns would change its size.
- Fold ranges and the single cut show how large the noise is: differences below about 0.006 PR-AUC mean nothing without pooling.
- Test was viewed in earlier reports (see [roadmap.md](roadmap.md)); nothing here used it.

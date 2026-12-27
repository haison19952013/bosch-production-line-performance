# XGBoost against NVIDIA Kumo Tabular on the Bosch data

Can a pretrained foundation model for tables replace a tuned XGBoost model on a rare-failure problem? We compared **the XGBoost model** of this project with **Kumo Tabular**, NVIDIA's model that makes predictions without being trained on your data.

**Status: draft, 26 December 2026.**

## The short answer

**We keep XGBoost.** Kumo ranks parts slightly better on average, but not reliably, and it finds the same failures.

| | XGBoost model | Kumo Tabular |
|---|---|---|
| PR-AUC, all test blocks (a random ranking: 0.006) | 0.1116 | **0.1184** |
| Better in | 2 of 4 time blocks | 2 of 4 time blocks |
| Failures found when 3% of the parts are flagged | **24.1%** | 23.8% |
| Cost, where flagging nothing is 100% | 80.8% | 80.7% |
| Time to score a million parts | about 17 s, processor | about 80 min, graphics card |
| Training and tuning on our data | yes | none |

Still, a model that had never seen factory data came level with a tuned one on its first try. That makes it a strong and quick baseline.

## 1. The problem and the test

Each row is one part from a Bosch production line, with anonymized measurements from up to 50 stations. We predict whether the part fails its final check.

- **Failures are rare:** 0.58% of 1.18 million parts. We therefore use PR-AUC, not accuracy or ROC-AUC.
- **Most cells are empty,** because each part visits only some stations.
- **The process changes over time.** The failure rate falls from 0.91% in the first test block to 0.31% in the third.

**Test design.** We use four time-ordered blocks of about 142,000 parts each. For each block, a model may only use parts that were finished, with a known result, before the block starts. In total that gives 567,917 test parts with 3,500 failures.

Both models were built again for every block. The model file that the XGBoost model uses in production cannot be tested this way, because it was trained on the parts of these blocks.

**Decision rule, written before the run.** Kumo wins only if all three hold:

1. The 95% bootstrap interval of the PR-AUC difference is above 0.
2. It is not worse in at least 3 of 4 blocks.
3. It does not find fewer failures when 3% of the parts are flagged.

## 2. How the two models work

| | XGBoost model | Kumo Tabular |
|---|---|---|
| Type | 3 × 277 boosted trees, depth 4 | Pretrained transformer, 214 million parameters |
| Learns from our data by | fitting trees | reading labelled examples at prediction time |
| Columns | 767 | the 100 best per block, ranked by XGBoost gain |
| Labelled parts per fit | all failures, 33 random passes for each | all failures plus random passes, 60,000 in total |
| Averaged over | 3 seeds | 8 random sets of examples |
| Tuning on our data | yes | none |

**In-context learning in short.** Kumo was trained once by NVIDIA, on synthetic tables only. We give it 60,000 parts with known results (the *context*) and new parts without results. It predicts the new parts from the examples, and its weights never change. A language model given a few examples in the prompt works in a similar way.

**Correcting the probabilities.** Both models see far more failures than the factory has, so their raw probabilities are too high. We fix this by multiplying the odds by the share of passes that was kept. For example, in block 1 Kumo's context holds 15.6% of the passes. A raw 10% means odds of 0.111. Times 0.156 that is 0.0174, or a probability of 1.7%.

**XGBoost with 100 columns: separating the model from the columns.** Kumo works with 100 columns and the XGBoost model with 767, so a direct comparison mixes two effects. We therefore also trained XGBoost on Kumo's 100 columns.

## 3. Which one ranks better?

PR-AUC per time block:

| Model | Block 1 | Block 2 | Block 3 | Block 4 | All |
|---|---|---|---|---|---|
| XGBoost model, 767 columns | 0.1457 | 0.1237 | 0.0964 | 0.0827 | 0.1116 |
| XGBoost with 100 columns | **0.1466** | 0.1287 | **0.0969** | 0.0852 | 0.1147 |
| Kumo, 100 columns | 0.1334 | **0.1422** | 0.0815 | **0.1012** | **0.1184** |

Is the difference real?

| Comparison | Difference | Interval, resampling parts | Interval, resampling 20 periods |
|---|---|---|---|
| Kumo minus the XGBoost model | +0.0068 | +0.0018 to +0.0109 | -0.0049 to +0.0206 |
| Kumo minus XGBoost with 100 columns | +0.0036 | -0.0013 to +0.0084 | -0.0076 to +0.0172 |

- **Against the XGBoost model,** the usual interval is above 0. Failures come in bursts, though, so single parts are not independent. When we resample whole periods, the interval includes 0.
- **On the same columns,** neither interval shows a difference. Part of Kumo's lead over the XGBoost model comes from using fewer columns, which also helped XGBoost.

By the rule, the first condition is met and the other two are not: Kumo is worse in 2 of 4 blocks, and finds 0.3 points fewer failures at 3% flagged. **The decision is no-go.**

**What mattered for Kumo:**

- **Averaging matters a lot.** One set of examples gives a PR-AUC between 0.074 and 0.116, eight sets together 0.118.
- **Model size matters.** The small version reaches 0.0999 on the same 100 columns.
- **More columns did not help.** The small version falls to 0.0936 with 415 to 448 columns. NVIDIA pretrained the model on at most 100.

**Outside check on Kaggle: a higher score for the wrong reason.** Kaggle's test parts are mixed in time with the training parts, which is an easier question than predicting later parts. The score is MCC. It did not influence the decision.

| Model | Threshold | Private | Public |
|---|---|---|---|
| XGBoost model | best on our blocks | 0.248 | 0.236 |
| Kumo | best on our blocks | **0.276** | **0.263** |
| XGBoost model | cost rule | 0.212 | 0.204 |
| Kumo | cost rule | 0.198 | 0.187 |

With the best threshold, Kumo looks clearly better. But the Bosch data contains **copies**: some parts appear twice, with nearly the same measurements and neighbouring Ids. Kaggle split the parts at random, so a test part can have a copy with a known result in the training data.

| Kaggle parts | Number | Have a copy that failed |
|---|---|---|
| All | 1,183,748 | 0.3% |
| Flagged by both | 3,090 | 10.3% |
| Flagged only by the XGBoost model | 306 | 27.1% |
| Flagged only by Kumo | 809 | **62.3%** |

Most of Kumo's extra alerts are parts whose copy failed. Kumo has every known failure in its context at prediction time, so it can recognize a copy. A factory would not have that information: in many pairs, the second record did not exist yet when the first part was checked. Our time blocks keep copies on the same side, and there the advantage is not reliable.

The Kaggle score itself is fair: Kumo saw only the files of the competition. It answers how well the model does in the competition, not how well it would predict failures in a factory. The 62% is strong evidence but not proof, because the results of the Kaggle parts are not public. The direct test, removing all training parts that have a copy in the Kaggle file, was not run.

The lesson is wider than this project: **an in-context model can exploit near-duplicates more easily than a tree model, so a random split can flatter it.**

## 4. Do they find the same failures?

Almost exactly. Each model flags its riskiest 1% of parts in every block:

| Failures | Number | Share |
|---|---|---|
| Found by both | 737 | 21.1% |
| Found only by the XGBoost model | 15 | 0.4% |
| Found only by Kumo | 20 | 0.6% |
| Missed by both | 2,728 | 77.9% |

- **Kumo's better PR-AUC comes mainly from a better order at the top,** not from finding other failures.
- **The limit is probably the data, not the model.** Two very different models miss the same 78%.
- **There is one dominant pattern.** 81% of the failures found by both took a special route (station S32 but not S33). Only about 0.5% of all parts take it. Of the failures both models miss, almost none did.
- **Averaging the models adds nothing useful:** PR-AUC 0.1186 against 0.1184 for Kumo alone.

## 5. Do they rely on the same stations?

Yes. We shuffled all columns of one station at a time and measured how much PR-AUC falls:

| Station | Fall, Kumo | Fall, XGBoost with 100 columns |
|---|---|---|
| L1_S24 | 0.040 | 0.052 |
| L3_S32 | 0.037 | 0.032 |
| L3_S38 | 0.014 | 0.018 |
| Each other station | 0.005 or less | 0.004 or less |

This says what the models use, not what causes failures. For speed, it uses one set of examples for Kumo, one shuffle per station and a sample of the passes.

## 6. Alerts and probabilities

A false alarm costs 10 and a missed failure 500 (assumed values). Flagging a part therefore pays off from a probability of 10/510 = 1.96%. Before applying this limit, we shift the scores to the recent failure rate.

| Flagged by | Parts | Failures found | Flagged parts that fail | Cost |
|---|---|---|---|---|
| XGBoost model | 3,144 | 722 (20.6%) | 23.0% | 80.8% |
| Kumo | 3,801 | 736 (21.0%) | 19.4% | 80.7% |
| Both agree | 2,573 | 708 (20.2%) | **27.5%** | 80.8% |

Kumo finds 14 more failures but flags 657 more parts, so the cost is about the same. Requiring both models to agree gives cleaner alerts, also at about the same cost.

**Can the probabilities be trusted?** This table compares the mean prediction, before the shift, with the real failure rate:

| Block | Real rate | XGBoost model | Kumo |
|---|---|---|---|
| 1 | 0.91% | 0.76% | 0.96% |
| 2 | 0.89% | 0.78% | 1.09% |
| 3 | 0.31% | 0.77% | **1.22%** |
| 4 | 0.35% | 0.48% | 0.50% |

Both are too high when failures suddenly become rarer, and Kumo more so: in block 3 it predicts four times the real rate. One reason we found is that it keeps scoring parts from station S24 as risky after a burst of failures there has ended.

## 7. What does it take to run?

Kumo ran on an RTX 3060 with 12 GB, the XGBoost model on a desktop processor.

| | XGBoost model | Kumo, 8 sets of examples |
|---|---|---|
| Preparation | 75 s of training | 37 s to read each set |
| 1 part, online | 0.2 s, with the reasons per station | about 0.9 s* |
| 14,200 parts (one batch) | under 1 s* | about 70 s* |
| 1 million parts | about 17 s* | about 80 min* |
| Memory for a service | normal memory | about 9.5 GiB of graphics memory* |
| Service start-up | not measured | about 5 min* |
| Size on disk | 2 MB | 855 MB |

\* Calculated from measured speeds, not run as such. The times for the XGBoost model cover the whole request for one part, and only the scoring for a batch.

Kumo is fast enough for parts that arrive one by one. It is slow for scoring a long history.

There is one advantage we did not test: new results can be added to Kumo's examples without retraining. The examples must still be read again.

## 8. When to choose which

| Situation | Our choice |
|---|---|
| You already have a tuned model and care about cost and speed | XGBoost |
| You need a strong baseline quickly, without tuning | Kumo Tabular |
| You have millions of rows to score often | XGBoost |
| You have no graphics card | XGBoost |
| You must explain single predictions | XGBoost, with fast SHAP values |
| You have a small table, up to about 60,000 rows and 100 columns | Try both; Kumo was pretrained on this size |

The first three rows follow from our measurements. The last three are our judgement.

## 9. Limits of this comparison

- **One dataset.** It is anonymized, very sparse and changes over time. This says little about other problems.
- **One Kumo setting.** We fixed the size, the columns and the number of examples before the run. Tuning might improve it.
- **The setup favours XGBoost in two ways.** It ranked the 100 columns, and the settings of the XGBoost model were tuned on these same four blocks.
- **Only four blocks,** with failures in bursts. A real difference of less than about 0.01 PR-AUC can stay hidden.
- **The final test covers only the XGBoost model.** On the last 20% of the parts it scores much lower than on these blocks: PR-AUC 0.030, cost 90.9% ([final_test.md](results/final_test.md)). Kumo was not scored there, so we do not know whether it would have held up better.

## Where the numbers come from

| Topic | Report |
|---|---|
| Main comparison, intervals, probabilities | [foundation_model.md](results/foundation_model.md) |
| Small model, more columns, speed and memory | [foundation_model_columns.md](results/foundation_model_columns.md) |
| Same failures, alerts, averaging | [model_overlap.md](results/model_overlap.md) |
| Stations | [foundation_model_stations.md](results/foundation_model_stations.md) |
| Rule, sources and limits, written before the run | [foundation_model_plan.md](foundation_model_plan.md) |
| Kaggle files of the XGBoost model and of Kumo, copies | [kaggle_submission_v3.md](results/kaggle_submission_v3.md), [kaggle_submission_kumo.md](results/kaggle_submission_kumo.md) |

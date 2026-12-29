# Model card: part_failure_xgb

**In short:** this model gives each finished part a probability of failing the final quality check. It reliably finds one small group of risky parts and misses about 9 of 10 failures. Use it to choose parts for an extra inspection, never to declare a part good.

**Status: draft, 27 December 2026.** Model in use: `part_failure_xgb/20261227-082113`. It is a study project on public data and has never run in a factory.

## The model

| | |
|---|---|
| Type | XGBoost, 3 × 277 trees of depth 4, averaged over three random seeds |
| Input | One part: its measurements and codes from up to 50 stations, turned into 767 columns, most of them empty |
| Output | Probability of failure and an alert (yes or no). The web service also names the stations that raised the score |
| Alert rule | Probability of at least 1.96%. For files, the batch is first shifted to the recent failure rate; the web service never shifts |
| Trained on | 1,183,165 parts with 6,877 failures (0.58%) from the [Bosch Kaggle competition](https://www.kaggle.com/c/bosch-production-line-performance) of 2016 |
| Speed | About 75 seconds to train, about 17 seconds to score a million parts, no graphics card |

The threshold of 1.96% follows from assumed costs: 10 for checking a good part, 500 for missing a bad one. **Bosch published no costs,** so replace them with your own.

## When to use it

| Suitable | Not suitable |
|---|---|
| Choosing finished parts for an extra check, just before the final result is known | Early warning on the line. It needs measurements from all stations |
| Studying rare failures, leakage and drift | Skipping inspection of parts without an alert |
| | Finding causes. All names and values are anonymized |
| | Any other product or factory without training it again |

## How well it works

The score comes from one locked test. The rules were [written down first](final_evaluation_protocol.md), then the model was trained on the first 80% of the parts in time and scored once on the last 20%.

| | Final test | Time blocks used for tuning |
|---|---|---|
| Parts, failures | 236,616, 964 (0.407%) | 567,917, 3,500 (0.616%) |
| PR-AUC (random: the failure rate) | **0.030** (0.017 to 0.052) | 0.112 |
| Failures caught by the alerts | **103 of 964 (11%)** | 722 of 3,500 (21%) |
| Alerts that were real failures | 103 of 889 (12%) | 722 of 3,144 (23%) |
| MCC | **0.108** (0.075 to 0.144) | 0.213 |
| Cost, where flagging nothing is 100% | **90.9%** (87.1% to 94.1%) | 80.8% |

In brackets: 95% bootstrap intervals. **Expect the left column on new parts, not the right one:** the settings were chosen on the time blocks. PR-AUC also depends on the failure rate, so the two columns are not directly comparable on that row. Between the four blocks it already ranged from 0.083 to 0.146.

**The model in use has no score of its own.** After the test, the same recipe was trained again on all labelled parts, so no unseen labelled part is left. On Kaggle's hidden labels it reaches an MCC of 0.245 (private) and 0.237 (public) with a higher threshold. Kaggle mixes its parts in time with the training parts, which makes the task easier than predicting later production.

## Where it works and where it does not

Final test, by group of parts:

| Group | Parts | Failures | Caught | False alarms |
|---|---|---|---|---|
| Special route: measured at station L3_S32 but not at L3_S33 | 1,239 | 107 | **103** | 784 |
| Elsewhere, measured at L1_S24 | 2,664 | 12 | 0 | 1 |
| All other parts | 232,713 | 845 | **0** | 1 |

- **All failures it caught are on the special route,** which holds 0.5% of the parts.
- **A one-line rule comes close.** Flagging the whole special route would cost 91.2%, against 90.9% for the model. This was calculated after the result was seen.
- **The probabilities are only useful at the top.** The riskiest 0.5% of parts were given 7.6% on average and 9.0% failed. Among the other parts, the score hardly separates good from bad.

## Known risks

- **The process changes.** The failure rate was 0.73% in the first 60% of the parts, 0.31% in the next 20% and 0.41% in the last 20%. On the special route it fell from 20.5% in the time blocks to 8.6% in the test.
- **Retraining often may help or do nothing.** In a replay of older parts it lowered the cost from 84.4% to 75.0%. Most of that came from one burst of failures; without it, the cost fell from 87.9% to 84.9%. In the final test it made no difference.
- **The alert rule needs recent results.** Without them, or with fewer than 10,000 parts in a batch, the scores are not shifted.
- **Some records are copies.** 3.5% of the labelled records repeat an earlier record of the same part, probably after a retest. The model never uses the `Id`, but measurements at station L3_S38 mostly mark such second records. Leaving them out did not change the cost in the final test. PR-AUC fell from 0.030 to 0.028 for the model trained once, which may be chance, and more clearly for the model retrained at every batch (0.031 to 0.026).
- **The test period was not fully unseen.** Several early, weaker models were scored on it. Some decisions in the first weeks cited those scores; no choice after 20 December 2026 used them.
- **Lost data can look normal.** If the data of some stations is not delivered, the parts look as if they had skipped them ([what the monitor cannot see](architecture.md#monitoring)).

## Before using it for real

1. Replace the assumed costs, and compare the model with the one-line rule.
2. Ask the process owner what the special route is. If these parts are already known to be risky, the model adds little.
3. Run it silently next to the current process, and compare its alerts with the real results.
4. Retrain on recent parts, and watch it with `src/monitor.py`.

## More detail

| Topic | Page |
|---|---|
| Final test and its rules | [final_test.md](results/final_test.md), [final_evaluation_protocol.md](final_evaluation_protocol.md) |
| How splits and leakage change the score | [validation_report.md](validation_report.md) |
| Errors by group of parts | [error_analysis.md](results/error_analysis.md) |
| Training, serving, monitoring | [architecture.md](architecture.md) |
| Comparison with a pretrained NVIDIA model | [model_comparison.md](model_comparison.md) |

# Metric rationale

Only 0.58% of Bosch parts fail (6,879 of 1,183,747). A metric is useful here only if it still tells a good model from a poor one at that rate. This page says which metrics we headline, why, and what each one cannot tell us.

## What we report

| Metric | Question it answers | How we use it |
|---|---|---|
| **PR-AUC** | As we work down the ranked list to catch more failures, how many of the flagged parts are real failures? | Compare models within one split. Read it against the prevalence, which is what a random scorer gets. |
| **MCC** at a chosen threshold | If we must flag parts yes or no, how good is the decision overall? | Threshold chosen on validation, MCC reported on test. Bosch's own competition used MCC. |
| **Recall at a fixed alert rate** | If we can inspect only the top 1% or 5% of parts, how many failures do we catch? | Matches a real inspection capacity. Depends less on the failure rate. |
| **Expected cost** | Is flagging cheaper than not flagging? | Cost of a false alarm against a missed failure. Illustrative costs: 10 and 500 (from the Scania challenge). Bosch publishes none. |

Always next to them: the **prevalence** of the split, the **confusion matrix** at the chosen threshold, and (week 4) **calibration**. In week 8: bootstrap intervals.

## Why not accuracy or ROC-AUC

- **Accuracy.** Predicting "pass" for every part is right 99.4% of the time and catches nothing. In the synthetic experiment at 0.6% prevalence, the threshold with the best MCC has accuracy 0.991, below that all-pass 0.994. Higher accuracy means a worse model here.
- **ROC-AUC.** With the same model and the same signal, ROC-AUC stayed at 0.868 whether failures were 50% or 0.6% of the data, while PR-AUC fell from 0.867 to 0.092 and MCC from 0.57 to 0.15 ([prevalence_experiment.md](results/prevalence_experiment.md)). ROC-AUC counts false alarms as a share of the huge number of passes, so it hides the workload that false alarms create.

## What the Bosch baselines show

From [baselines.md](results/baselines.md), all models scored on the same unsampled test split (prevalence 0.407%):

- PR-AUC: logistic 0.0166 and default XGBoost 0.0120, against 0.0041 for the majority model. That is about 4 times better than random, which a bare "0.017" would hide.
- Inspecting the top 1% of parts catches about 11.6% of failures (logistic). That is a concrete number a process engineer can use.
- Cost at the valid-chosen threshold is 90.9% of the cost of flagging nothing. It is a small gain, but it is a gain, and it is stated against a clear alternative.

## Limits

- **Prevalence moves.** It is 0.73% in train, 0.31% in valid and 0.41% in test, and varies from 0.23% to 1.04% across time. PR-AUC and precision are therefore not comparable between splits, and a threshold tuned on valid meets a different base rate on test. Every score fell from valid to test.
- **The test set has 964 failures.** Small differences between models are within noise until we add bootstrap intervals.
- **MCC needs a threshold**, and a bad threshold gives a bad MCC for a good model. Pick it on validation only.
- **The costs are an assumption.** The cost ranking of models can change with the 10 to 500 ratio. Report the ratio with the result.
- **Probabilities are not calibrated.** Training on a 5.5% failure sample inflates them. Only rankings and thresholds are used for now.
- **The features are anonymized.** A good score here says nothing about physical causes.

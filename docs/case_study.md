# Case study: how good is a failure model, really?

**Predicting rare part failures on a Bosch production line, and finding out how much of the score was real.**

*Draft, 27 December 2026*

## The problem

Bosch published data on 1.18 million parts: anonymized measurements from up to 50 stations, and whether each part failed its final check. Only **0.58% fail**, so a model that always says "good" is 99.4% accurate and useless. The task was to rank the risky parts, and to give a score that would hold on future production.

## The same problem, four very different scores

| How it was measured | PR-AUC | Times better than chance |
|---|---|---|
| With leaked information, random split | 0.306 | 49 |
| Without the leak, random split | 0.139 | 22 |
| Without the leak, trained on the past and scored on later parts | 0.112 | 18 |
| **One locked test on the last 20% of the parts** | **0.030** | **7** |

*The first row uses an earlier version of the model. The failure rate differs between rows, so compare the last column.*

Any of these numbers could have gone into a report. Only the last one is an honest answer to "how well will this work next month?"

## What was found

**A leak in the row numbers.** Parts whose neighbour had almost the same `Id` failed 18 times as often as other parts. That looked like a great feature. But the two rows were copies of the same part, with 99.7% equal measurements, and in more than a third of the pairs the second one was written after the first had left the line. At prediction time it would not exist. Shuffling the `Id`s among parts with the same start time removed the gain, so the feature was banned from the model.

**A random split flatters the model.** The process changes over time. A random split lets the model learn from parts made at the same time as the ones it is scored on. Later decisions were therefore made on time-ordered blocks, using only results that were already known at that moment.

**Tuning uses up the validation data.** After dozens of experiments on the same blocks, their score could no longer be trusted. So the last 20% of the parts stayed locked. The method, the metrics and four yes/no questions were written down first, and then the test ran once.

## What the final test showed

- **The model beats chance and lowers the assumed cost by 9%** (95% interval: 6% to 13%).
- **It knows one pattern.** All 103 failures it caught, of 964, were on one unusual route through the line. A one-line rule for that route saves almost as much.
- **Retraining more often made no difference,** although it had looked like the biggest gain on older data.

The drop has two possible reasons that this test cannot separate: the unusual route failed less often in that period, and some of the earlier score was luck from tuning.

## What was built around it

- **Pipeline:** one feature function shared by training, batch scoring and a FastAPI service, so all three calculate the same columns.
- **Operations:** a model registry with rollback, drift and result monitoring, experiment tracking with MLflow, and a replay of past production that compares retraining schedules.
- **Tests:** 357 automated tests, including checks against leakage, run on made-up data with every push.
- **A second opinion:** NVIDIA's pretrained Kumo Tabular model reached the same level without any training on this data, but not a clear win ([comparison](model_comparison.md)).

## Lessons

1. **A feature that looks too good needs one question:** would this value exist when the prediction is made?
2. **Compare with a simple rule before praising a model.**
3. **Lock a test, write down the rules, and report the result,** even when it is a quarter of the number you hoped for.

**Limits:** one anonymized public dataset from 2016, assumed costs, and no factory deployment. Several early models had been scored on the test period at the start of the project, but no later decision used it.

[Model card](model_card.md) · [Validation report](validation_report.md) · [Final test](results/final_test.md) · [Architecture](architecture.md)

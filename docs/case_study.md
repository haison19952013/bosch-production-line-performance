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

*The first row uses an earlier version of the model; without the leak, that version scored 12 times better than chance. A model that guesses gets a PR-AUC equal to the failure rate: about 0.62% in the first three rows and 0.41% in the last. Dividing by it makes the rows roughly comparable, not exactly.*

Any of these numbers could have gone into a report. Only the last one is an honest answer to "how well will this work next month?"

## What was found

**A leak in the row numbers.** Parts whose neighbour had almost the same `Id` failed 18 times as often as other parts. That looked like a great feature. But the two rows were copies of the same part, with 99.7% equal measurements, and in more than a third of the pairs the second one was written after the first had left the line. At prediction time it would not exist. Shuffling the `Id`s among parts with the same start time removed the gain, so the feature was banned from the model.

**A random split flatters the model.** The process changes over time. A random split lets the model learn from parts made at the same time as the ones it is scored on. Later decisions were therefore made on time-ordered blocks, using only results that were already known at that moment.

**Tuning uses up the validation data.** After dozens of experiments on the same blocks, their score could no longer be trusted. So from then on the last 20% of the parts were locked. The method, the metrics and four yes/no questions were written down first, and then the test ran once.

## What the final test showed

- **The model beats chance and saves a little money.** With assumed costs of 10 for an unnecessary check and 500 for a missed failure, using its alerts costs 9% less than checking no parts at all (95% interval: 6% to 13%).
- **It knows one pattern.** All 103 failures it caught, of 964, were on one unusual route through the line. A one-line rule for that route saves almost as much (calculated after the test).
- **Retraining more often made no difference,** although it had looked like the biggest gain on older data.

Several things changed at once, and this test cannot separate them. The unusual route failed less often in that period. A station that gave 126 of the 722 failures caught earlier was hardly visited any more. And part of the earlier score may have been luck from tuning.

## What was built around it

- **Pipeline:** one feature function for batch scoring and a FastAPI service, and an automatic test that training uses exactly the same values.
- **Operations:** a model registry with rollback, drift and result monitoring, experiment tracking with MLflow, and a replay of past production that compares retraining schedules.
- **Tests:** 357 automated tests, including checks against leakage, run on made-up data with every push.
- **A second opinion:** NVIDIA's pretrained Kumo Tabular model reached the same level on the time-ordered blocks. It was not trained on this data; it only reads labelled examples when it predicts. It was not a clear win, and it was not part of the final test ([comparison](model_comparison.md)).

## Lessons

1. **A feature that looks too good needs one question:** would this value exist when the prediction is made?
2. **Compare with a simple rule before praising a model.**
3. **Lock a test, write down the rules, and report the result,** even when it is far below your earlier scores.

**Limits:** one anonymized public dataset from 2016, assumed costs, and no factory deployment. The test period was not fully unseen: early models were scored on it in the first weeks, and some early decisions cited those scores. No choice after 20 December 2026 used it.

[Model card](model_card.md) · [Validation report](validation_report.md) · [Final test](results/final_test.md) · [Architecture](architecture.md)

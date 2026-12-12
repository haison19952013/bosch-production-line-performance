# 01. The confusion matrix and the metrics built on it

## Goal

Build the confusion matrix and six metrics from scratch. Learn what each one means to someone who inspects parts. See why accuracy is useless at 0.6% prevalence.

## Setup

Create `exercises/metrics/work/ex01.py`. Use NumPy only for your functions. Import sklearn only to check.

Vocabulary used in every exercise:

- **Positive** = the part fails (`Response = 1`). **Negative** = the part passes.
- **Flag** = the model says "this part will fail, inspect it".
- TP: flagged and really fails. FP: flagged but passes (false alarm). FN: not flagged but fails (missed failure). TN: not flagged and passes.

## The running example

A shift produces 1,000 parts. 6 fail. The model flags 20 parts, and 4 of those really fail.

So TP = 4, FP = 16, FN = 2, TN = 978. Build these arrays to reproduce it:

```python
y_true = np.zeros(1000, dtype=int); y_true[:6] = 1
y_pred = np.zeros(1000, dtype=int); y_pred[:4] = 1; y_pred[6:22] = 1
```

## Tasks

1. Write `counts(y_true, y_pred) -> (tp, fp, fn, tn)` using boolean masks. Return Python ints.
2. Write one function per metric, each taking the four counts:
   - accuracy = (TP + TN) / all
   - precision = TP / (TP + FP)
   - recall (true positive rate, TPR) = TP / (TP + FN)
   - specificity = TN / (TN + FP)
   - false positive rate (FPR) = FP / (FP + TN) = 1 - specificity
   - F1 = harmonic mean of precision and recall
3. Decide what precision should return when nothing is flagged (TP + FP = 0). Pick 0.0, and write down why that is a convention, not a fact.
4. Run all six on the running example. Fill in this table in `work/answers.md`, then compare with the expected values below.

   | Metric | Value | One sentence for a process engineer |
   |---|---|---|

5. **The "predict all pass" trap.** Make a predictor that flags nothing. Compute all six metrics. Then make one that flags everything. Write down which metrics would fool a manager in each case.
6. Check every function against sklearn on the running example and on 200 random cases: `y = rng.random(5000) < 0.01`, `y_pred = rng.random(5000) < 0.05`, with `rng = np.random.default_rng(0)`.

<details><summary>Hint for task 1</summary>

`y = np.asarray(y_true).astype(bool)`, same for the prediction. Then `tp = int((y & p).sum())`. The other three follow with `~`.
</details>

<details><summary>Hint for task 6</summary>

`sklearn.metrics.confusion_matrix(y_true, y_pred)` returns `[[tn, fp], [fn, tp]]`. So `.ravel()` gives `tn, fp, fn, tp`, not `tp, fp, fn, tn`. Use `precision_score`, `recall_score` and `f1_score` with `zero_division=0` so they match your convention.
</details>

## Check

Running example (all verified):

| Metric | Expected |
|---|---|
| accuracy | 0.982 |
| precision | 0.2 |
| recall | 0.6667 |
| specificity | 0.9839 |
| FPR | 0.0161 |
| F1 | 0.3077 |

`sklearn.metrics.confusion_matrix(y_true, y_pred).ravel()` should give `[978, 16, 2, 4]`.

All-pass predictor: accuracy 0.994, recall 0, precision 0 by convention, specificity 1, FPR 0, F1 0.
All-fail predictor: accuracy 0.006, recall 1, precision 0.006, FPR 1, F1 about 0.0119.

Your functions should match `accuracy_score`, `precision_score`, `recall_score` and `f1_score` (with `zero_division=0`) to 1e-12 on all 200 random cases.

## Plain-English meanings, with the running example

Use these as a model for your own sentences. Do not copy them into your answers.

- **Accuracy**: share of all parts the model labels correctly. 98.2% here, but flagging nothing scores 99.4%, which is higher. So it tells you almost nothing about failures.
- **Precision**: of the parts we flag, how many really fail. 4 of 20, so 20%. Four out of five inspections find nothing.
- **Recall**: of the parts that really fail, how many we flag. 4 of 6, so 67%. Two bad parts still go to the customer.
- **Specificity**: of the good parts, how many we leave alone. 978 of 994.
- **FPR**: of the good parts, how many we wrongly flag. 16 of 994, about 1.6%. Small as a rate, but at 0.6% prevalence it is still four times the number of failures we catch.
- **F1**: one number that is high only when both precision and recall are high. It ignores TN completely.

## Say it in plain English

Write two or three sentences each in `work/answers.md`:

1. A manager says "the model is 99.4% accurate". What question do you ask, and why?
2. Explain precision and recall to a line engineer using "inspect" and "miss".
3. Why is a 1.6% false positive rate not small when only 0.6% of parts fail?

## Common mistakes

- Reading sklearn's `confusion_matrix` as `[[tp, fp], [fn, tn]]`. Rows are true labels, columns are predictions, and class 0 comes first.
- Treating `precision_score` returning 0.0 for an empty flag set as a measured value. It is `zero_division` filling in an undefined ratio, with a warning.
- Calling the positive class "pass". In this project the positive class is the rare one: fail.
- Comparing accuracy to 100% instead of to the all-pass baseline (1 minus prevalence).
- Quoting a metric without the prevalence. "Precision 20%" means something very different at 0.6% and at 20% prevalence.

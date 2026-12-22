# 01. Selection leakage

**Goal:** after this you can show how choosing columns on all the data inflates a score, and say when the effect is large.
**Time:** about 1.5 hours
**Setup:** create `exercises/leakage/work/ex01.py` with this generator. The features are pure noise, so no honest model can beat chance.

```python
import numpy as np


def make_noise(n, n_cols, prevalence, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_cols))
    y = np.zeros(n, dtype=int)
    y[: int(round(n * prevalence))] = 1
    return X, rng.permutation(y)
```

## The idea

With 1,000 noise columns, some will separate the failures from the passes by luck. If you pick those columns using all the labels, the luck in the validation part is picked too. The model then "finds" it again when you validate.

## Tasks

1. Write `top_k(X, y, k)`: return the `k` columns with the largest `|ROC-AUC - 0.5|`, each column used alone as a score.
2. Take `make_noise(4000, 1000, 0.05, seed)`, so 200 failures. **Leaky:** choose 50 columns on all rows, then run 5-fold cross-validation with `StratifiedKFold(5, shuffle=True, random_state=seed)` and `LogisticRegression(max_iter=1000)`. Collect the out-of-fold `decision_function` values and compute one ROC-AUC and one PR-AUC over all rows.
3. **Honest:** the same, but choose the 50 columns again inside each training fold.
4. Before you run it, write down what both should score. Then run seeds 0, 1 and 2.
5. Predict what happens to the leaky score in each case below, then run it:
   - a. 50 candidate columns instead of 1,000, still choosing 50
   - b. 200 candidate columns
   - c. 50 failures instead of 200 (prevalence 0.0125)
   - d. 16,000 rows, so 800 failures

<details><summary>Hint for task 1</summary>

Calling `roc_auc_score` 1,000 times per fold is slow. ROC-AUC is a rank statistic: with `r = scipy.stats.rankdata(X, axis=0)`, it equals `(sum of ranks of the failures - n1 * (n1 + 1) / 2) / (n1 * n0)`, for all columns at once.
</details>

<details><summary>Hint for task 5a</summary>

How many columns are left out when you choose 50 of 50?
</details>

## Check

Your `top_k` must agree with `roc_auc_score` on a few columns to 1e-12.

Ranges over seeds 0 to 2:

| Case | Leaky ROC-AUC | Honest ROC-AUC | Leaky PR-AUC | Honest PR-AUC |
|---|---|---|---|---|
| Base: 1,000 columns, 200 failures | 0.73 to 0.76 | 0.46 to 0.51 | 0.136 to 0.177 | 0.045 to 0.051 |

<details><summary>Results for task 5 (open after writing your predictions)</summary>

| Case | Leaky ROC-AUC | Honest ROC-AUC |
|---|---|---|
| a. 50 candidates | 0.48 to 0.54 | identical to leaky |
| b. 200 candidates | 0.64 to 0.66 | 0.49 to 0.53 |
| c. 50 failures | 0.87 to 0.92 | 0.43 to 0.54 |
| d. 800 failures | 0.63 to 0.65 | 0.50 to 0.52 |
</details>

- The honest PR-AUC must sit close to the prevalence, 0.05 in the base case.
- The full set of cases took under a minute in the reference run.

## Say it in plain English

1. "I got 0.75 ROC-AUC on data with no signal." Explain how, to someone who has never heard of leakage.
2. What makes selection leakage worse, and what makes it smaller?
3. Bosch has thousands of failures. Would you expect a large effect there? Write your answer, then compare with section 3 of [the validation report](../../docs/validation_report.md).

## Common mistakes

- Choosing the columns once per seed on "the training data" while cross-validation later uses those same rows for validation.
- Reading an honest ROC-AUC of 0.46 as a bug. With 200 failures, chance alone moves it by a few hundredths.
- Concluding that a small measured effect means the habit is safe. It depends on the number of failures and candidates, so always choose inside the training split.

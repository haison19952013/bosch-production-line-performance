# 02. Random, grouped and time-ordered splits

**Goal:** after this you can show why a random split overstates a model when parts share a batch, and choose a split that does not.
**Time:** about 1.5 hours
**Setup:** create `exercises/leakage/work/ex02.py` with this generator.

```python
import numpy as np


def make_batches(n_batches, size, seed):
    rng = np.random.default_rng(seed)
    batch = np.repeat(np.arange(n_batches), size)  # batches run one after the other in time
    n = len(batch)
    signal = rng.normal(size=n)  # a real cause, different for each part
    sensors = rng.normal(size=(n_batches, 3))[batch] + rng.normal(scale=0.05, size=(n, 3))
    effect = rng.normal(scale=1.5, size=n_batches)[batch]  # good and bad batches
    p = 1 / (1 + np.exp(-(-4.5 + signal + effect)))
    y = (rng.random(n) < p).astype(int)
    return np.column_stack([signal, sensors]), y, batch
```

Use `make_batches(400, 50, seed)`: 20,000 parts, 3% to 5% failures.

## The idea

The three sensors do not cause failures. They only take nearly the same value for every part of a batch, so together they work as a batch fingerprint. A model can memorise "this fingerprint was a bad batch". That helps only if other parts of the same batch are in the training data. On a new batch it is useless.

## Tasks

1. Write `cv(X, y, splits)`. For each (train, evaluation) pair, fit `RandomForestClassifier(100, min_samples_leaf=5, random_state=0, n_jobs=4)`, then compute ROC-AUC and lift (PR-AUC divided by the prevalence of the evaluation part). Return the means over the folds.
2. Score all four features under three schemes:
   - random: `StratifiedKFold(5, shuffle=True, random_state=seed)`
   - grouped: `GroupKFold(5)` with the batch as the group
   - time-ordered: cut the batches into five equal periods. Evaluate on periods 2 to 5, each time training on all earlier periods.
3. Write down which schemes you expect to agree, then run seeds 0, 1 and 2.
4. Repeat with the `signal` column only. What do you expect now?
5. Control: use `make_batches(20000, 1, seed)`, where every part is its own batch. Compare random and time-ordered again.

<details><summary>Hint for task 2</summary>

`GroupKFold(5).split(X, y, batch)` never puts one batch on both sides. For time order, `batch < 80 * k` is everything before period `k + 1`.
</details>

## Check

Ranges over seeds 0 to 2:

| Features | Scheme | Lift | ROC-AUC |
|---|---|---|---|
| all four | random | 3.6 to 4.7 | 0.75 to 0.78 |
| all four | grouped | 2.1 to 2.5 | 0.66 to 0.68 |
| all four | time-ordered | 2.0 to 2.3 | 0.64 to 0.67 |

<details><summary>Results for tasks 4 and 5 (open after writing your predictions)</summary>

- Signal only: the three schemes agree, with ROC-AUC from 0.59 to 0.64. No fingerprint, nothing to memorise.
- Batches of one part: random and time-ordered agree, with lift from 2.0 to 2.5 in both. The sensors are still there, but no two parts share them.
</details>

- No batch may appear on both sides of a grouped split. Assert it.
- The whole script took about one minute in the reference run.

## Say it in plain English

1. Why did the random split overstate the model? Name what the model memorised.
2. Grouped and time-ordered splits agree here. Describe a situation where the grouped split would still be too optimistic. (Think about what changes over months.)
3. In Bosch the shared thing is a copy of the same part's record. Explain how that compares with this exercise, using section 5 of [the validation report](../../docs/validation_report.md).

## Common mistakes

- Comparing PR-AUC across schemes with different prevalence. Compare lift or ROC-AUC, and state the prevalence. Lift has its own flaw: it can grow just because prevalence falls.
- Thinking stratified means safe. Stratifying only keeps the failure share equal. It does nothing about batches.
- Dropping the batch column and assuming the problem is gone. Here the batch number was never a feature, and the sensors gave it away.

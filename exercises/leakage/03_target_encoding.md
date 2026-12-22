# 03. A leaked target encoding, and how to detect it

**Goal:** after this you can build a feature from the label without leaking, and find the leak in one that does.
**Time:** about 2 hours
**Setup:** create `exercises/leakage/work/ex03.py` with this generator. The route has **no** effect on failure.

```python
import numpy as np
import pandas as pd


def make_routes(n, n_routes, seed):
    rng = np.random.default_rng(seed)
    w = 1 / np.arange(1, n_routes + 1)  # a few common routes, many rare ones
    route = rng.choice(n_routes, n, p=w / w.sum())
    x = rng.normal(size=(n, 3))
    p = 1 / (1 + np.exp(-(-4.2 + 0.8 * x[:, 0] + 0.4 * x[:, 1])))
    y = (rng.random(n) < p).astype(int)
    return pd.DataFrame(x, columns=["x0", "x1", "x2"]).assign(route=route, y=y)
```

Use `make_routes(60_000, 20_000, seed)`. The first 40,000 rows are training, the last 20,000 are test. Test prevalence is about 2.0% to 2.2%.

## The idea

Target encoding replaces a category with the failure rate seen for that category. For a route with one part, that "rate" is the part's own label. Smoothing pulls small routes towards the overall rate:

`encoding = (failures + 5 * prior) / (parts + 5)`

where `prior` is the overall failure rate of the rows you computed it from.

## Tasks

The model is always `XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, n_jobs=4, random_state=0)`, fitted on training rows and scored by PR-AUC on test rows. The features are `x0`, `x1`, `x2` and one version of the encoding.

1. **None:** no encoding. This is the reference.
2. **Leaky:** failure rates from all 60,000 rows, test labels included.
3. **Own label included:** rates from the training rows only, but each training row counts towards its own rate.
4. **Leave-one-out:** as in 3, but remove the row's own label and count before computing its rate. Test rows use the plain training rates.
5. **Out-of-fold:** split the training rows into 5 random folds and encode each fold with rates from the other four. Test rows use rates from all the training rows.
6. For each version record the test PR-AUC and the encoding's share of the total XGBoost gain. The route is useless, so predict first: which versions should match "none"?
7. For version 4, take one route with several parts and print the encoding of its failed and passed rows. Explain what the model learns from it.

<details><summary>Hint for task 4</summary>

`failures = rate_sum[route] - y` and `parts = rate_count[route] - 1`, then apply the same smoothing.
</details>

<details><summary>Hint for task 6</summary>

`model.get_booster().get_score(importance_type="gain")` returns a dict. A feature that is never used is missing from it.
</details>

## Check

- "None" gives a test PR-AUC of 0.056 to 0.077 over seeds 0 to 2.
- "Leaky" gives 0.34 to 0.36, with a useless feature.
- In your out-of-fold version, changing the label of one training row must not change that row's own encoding. Test this in code.

<details><summary>Results for versions 3 to 5 (open after writing your predictions)</summary>

| Version | Test PR-AUC | Share of gain |
|---|---|---|
| own label included | 0.031 to 0.038 | 62% to 67% |
| leave-one-out | 0.038 to 0.040 | 42% to 43% |
| out-of-fold | 0.054 to 0.070 | 9% to 11% |

Versions 3 and 4 never touched a test label, and still scored worse than no encoding. The leak is inside the training rows: the model trusts a feature that will not behave that way on new parts.
</details>

## Detect it

Pretend you received version 2 from a colleague and see only the feature values. Go through these checks and write down what each one says:

1. **Too good:** how does the score compare with everything else you tried?
2. **Importance:** does one feature dominate? This is a hint and not proof. On Bosch a leaked encoding took only 3% to 4% of the gain.
3. **Availability:** at the moment a part is scored, does this value exist? Whose labels are in it?
4. **Rebuild:** compute it again with only the data available at that moment. How much of the gain is left?

## Say it in plain English

1. "How do you detect data leakage?" Answer aloud in about 2 minutes. Use this lab as the example. This is the week 6 interview question.
2. Why does leave-one-out leak, although the part's own label was removed?
3. Your encoding passes all checks but the gain is small. Would you keep it? What would you need to know?

## Common mistakes

- Using training rates for the training rows because "the test labels are untouched". Version 3 shows the cost.
- Reading low importance as proof that a feature is safe.
- Forgetting time. On a real line the rates must also come only from parts whose final check was finished before the scored part.

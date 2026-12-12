# 02 Random forest

## Goal

Turn your tree into a random forest: bootstrap rows, random feature subsets at each split, out-of-bag (OOB) error. Show with an experiment that averaging reduces variance.

## The idea

A deep tree has low bias and high variance: change the training set a little and the tree changes a lot. Averaging $B$ predictors each with variance $\sigma^2$ and pairwise correlation $\rho$ gives variance

$$\rho \sigma^2 + \frac{1 - \rho}{B} \sigma^2.$$

More trees shrink the second term. The first term only shrinks if the trees are less correlated. A random forest attacks both:

- **Bagging.** Each tree trains on a bootstrap sample: $n$ rows drawn with replacement. Each tree sees a different version of the data.
- **Random feature subsets.** At each split, the tree may only choose among `max_features` randomly picked features. Strong features can no longer dominate every tree, so trees decorrelate.

A bootstrap sample leaves out about $(1 - 1/n)^n \approx e^{-1} \approx 36.8\%$ of the rows. For each row, the trees that did not see it form a small forest that can predict it honestly. That is the OOB prediction. OOB error is a free validation estimate, with one caveat: it assumes rows are exchangeable. With time-ordered data like Bosch, OOB is optimistic in the same way a random split is.

Boosting (next file) uses shallow trees and reduces bias instead. Keep the contrast in mind.

## Setup

```python
from sklearn.datasets import make_friedman1
X_te, y_te = make_friedman1(n_samples=1000, n_features=10, noise=1.0, random_state=100)
# training sets: one per seed s in 0..4
X, y = make_friedman1(n_samples=1000, n_features=10, noise=1.0, random_state=s)
```

Ten features, of which only the first five matter. The noise variance is 1, so no model can get test MSE below about 1.

## Tasks

1. **Random tree.** Add `max_features` and an `rng` to your tree from 01. At each node, draw `max_features` feature indices without replacement and search only those.
2. **Forest.** `fit_forest(X, y, n_trees, max_features, seed)`: for each tree, draw `idx = rng.integers(0, n, n)`, fit a deep tree (`max_depth` large, `min_samples_leaf=1`) on `X[idx], y[idx]`. Predict by averaging.
3. **OOB.** While fitting, keep for every row the sum of predictions from trees that did not see it, and a count. OOB prediction = sum / count. Report OOB MSE and the fraction of rows with count > 0.
4. **Bias and variance experiment.** For seeds 0 to 4: train one deep tree and one forest (100 trees, `max_features=3`) on that seed's training set. Predict on the fixed test set. Report
   - test MSE of each model, per seed;
   - the variance across the 5 seeds of each model's prediction at each test point, averaged over test points.
5. **Plot.** Test MSE against number of trees (1 to 100) for one seed. Save to `work/figures/02_forest_ntrees.png`.
6. **Feature subset sweep.** For one seed, try `max_features` in 1, 3, 5, 10. Note that `max_features=10` is plain bagging.
7. **Qualitative comparison.** Fit `RandomForestRegressor(n_estimators=100, max_features=3, oob_score=True, random_state=s)`. Compare its test MSE and OOB MSE (`np.mean((rf.oob_prediction_ - y)**2)`) with yours. They will not match number for number; random streams differ.

<details>
<summary>Hint: rows left out of a bootstrap sample</summary>

`np.setdiff1d(np.arange(n), idx)` gives the OOB rows. Duplicates in `idx` are fine for fitting; your tree already handles repeated rows.
</details>

<details>
<summary>Hint: speed</summary>

At this size one deep tree takes well under a second, so 100 trees take a few seconds. If it is much slower, profile the split search from 01 first.
</details>

<details>
<summary>Hint: measuring variance across training sets</summary>

Stack the 5 prediction vectors into a `(5, 1000)` array `P`. Then `P.var(axis=0).mean()`.
</details>

## Check

Measured with a reference implementation (your numbers will differ slightly because random draws differ):

| Quantity | Single deep tree | Forest, 100 trees, `max_features=3` |
| --- | --- | --- |
| Test MSE, seeds 0 to 4 | 8.3 to 9.2 | 3.6 to 4.0 |
| OOB MSE | not applicable | 4.0 to 4.6 |
| Mean variance across the 5 training sets | about 4.9 | about 0.3 |

- Your forest's test MSE should be within about 0.3 of `RandomForestRegressor` with the same settings (it was 3.7 to 4.1).
- Every training row should have at least one OOB prediction with 100 trees.
- OOB MSE should be close to, and usually a bit above, test MSE.
- The variance column is the point of the exercise: more than ten times lower for the forest.

## Say it in plain English

Explain why 100 noisy, overfit trees can beat one carefully grown tree. Use the words "variance" and "correlated" and nothing more technical.

## Common mistakes

- Sampling features once per tree instead of once per split. That is a different (weaker) model.
- Computing OOB error with all trees, including those that saw the row. That is training error.
- Limiting tree depth "to avoid overfitting". Forest trees are meant to be deep; averaging handles the variance.
- Using the same `rng` state for every tree, so all bootstrap samples are identical.
- Claiming OOB error is a fair estimate on time-ordered data. It is a random split in disguise.

# 05 Missing values and class imbalance

## Goal

Two things Bosch forces on you. First, teach your XGBoost-style tree to learn a default direction for missing values, and match xgboost on data with NaN. Second, add sample weights and `scale_pos_weight`, and measure what they do to PR-AUC and to predicted probabilities on a 1% positive dataset.

## The idea: missing values

XGBoost never imputes. At each split it scans only the rows where the feature is present. The rows where it is missing form one block with sums $G_m, H_m$. For every threshold it tries two options:

- missing go left: $G_L = G_{L,\text{present}} + G_m$, and the same for $H$;
- missing go right: $G_R$ gets the block instead.

It keeps the best (threshold, direction) pair. The direction is stored in the node as the default. At prediction time, a NaN follows the default. So missingness is learned, per node, from the gradients. In Bosch data, where a part skips a station, "missing" says something about the part's route, and the tree can use it directly.

One extra candidate: all present rows on one side, all missing rows on the other. xgboost writes it as "present go left, missing go right" with a threshold above the largest present value.

## The idea: imbalance

A sample weight $w_i$ multiplies the row's $g_i$ and $h_i$. Every sum ($G$, $H$) becomes weighted, so splits, leaf weights and `min_child_weight` all see the weights. `scale_pos_weight=k` is the same thing with $w_i = k$ for positives and $1$ for negatives.

Effect on probabilities: the model now minimises a loss where each positive counts $k$ times. Its predictions estimate the positive rate in a reweighted world, so they come out inflated. The ranking of rows can stay similar, but it is not guaranteed to.

## Setup

Missing-value data (run for `seed` in 0, 1, 2):

```python
X, y = make_classification(n_samples=3000, n_features=8, n_informative=5,
                           weights=[0.9], flip_y=0.02, random_state=seed)
rng = np.random.default_rng(seed)
X = X.copy()
X[rng.random(X.shape) < 0.3] = np.nan                    # 30% missing at random
X[(y == 1) & (rng.random(len(y)) < 0.5), 0] = np.nan     # missingness in f0 says "positive"
X_tr, y_tr, X_te, y_te = X[:2000], y[:2000], X[2000:], y[2000:]
```

Imbalanced data (run for `seed` in 0, 1, 2):

```python
X, y = make_classification(n_samples=20000, n_features=10, n_informative=4,
                           n_redundant=2, weights=[0.99], flip_y=0, class_sep=1.0,
                           random_state=seed)
X_tr, y_tr, X_te, y_te = X[:14000], y[:14000], X[14000:], y[14000:]
```

The imbalanced test sets have about 50 to 65 positives. PR-AUC on so few positives is noisy; that is why you run three seeds.

Use `sklearn.metrics.average_precision_score` for PR-AUC. Always print the test prevalence next to it: a random model scores about the prevalence.

## Tasks

### Part A: missing values

1. **Split search with a missing block.** In your split function, separate NaN rows, sort and scan the present rows, and score each cut twice (missing left, missing right). Add the "present vs missing" candidate. Return the direction too.
2. **Store and use the default.** Each internal node keeps `default_left`. `predict` sends NaN that way. Training rows must follow the same rule as during fitting.
3. **Check against xgboost** (expect most, not all, runs to match; see the check) (`XGBClassifier`, `tree_method="exact"`, 50 trees, `learning_rate=0.3`, `base_score=float(y_tr.mean())`, `max_depth` 3 and 6). xgboost reads `np.nan` as missing by default.
4. **Compare strategies** with your own code, same settings (depth 3), three seeds, test PR-AUC:
   - learned default direction;
   - missing always sent left (no direction search);
   - mean imputation from the training split, then no NaN at all.
5. **Optional: exact tie rules.** Implement the rules in the second hint and get test predictions to match too.

### Part B: imbalance

6. **Weights.** Add `sample_weight` to your booster: multiply $g$ and $h$ by it each round. Check against xgboost with `scale_pos_weight` in 1, 10, 99 on the imbalanced data (`max_depth=3`, `learning_rate=0.1`, 100 trees, `base_score=float(y_tr.mean())`). Also confirm that xgboost's `scale_pos_weight=k` and `fit(..., sample_weight=w)` give identical predictions.
7. **Predict before you run.** Write down what you expect `scale_pos_weight=10` and `99` to do to (a) PR-AUC and (b) the mean predicted probability compared with the test prevalence.
8. **Run it.** Three seeds, three values of `scale_pos_weight`. Table: PR-AUC, mean predicted probability, test prevalence.
9. **Undo the inflation?** Try dividing the predicted odds by $k$ and converting back. Does the mean probability now match the prevalence?
10. **Plot** a reliability curve (binned mean prediction against observed rate) for `scale_pos_weight` 1 and 99. Save to `work/figures/05_reliability.png`. With about 60 positives, use few bins (5 to 10, quantile-based).

<details>
<summary>Hint: scanning with a missing block</summary>

Compute `G_m, H_m` once per feature per node. With cumulative sums `cg, ch` over present rows sorted by `x`, the left stats for "missing left" are `cg[:-1] + G_m`. The right stats always come from the node total minus the left. Apply the `min_child_weight` mask after adding the block.
</details>

<details>
<summary>Hint: xgboost's tie rules (for task 5)</summary>

When a node has no NaN for a feature, or its NaN rows have near-zero gradients, both directions give the same score, so the default is decided by tie rules. What xgboost 3.4.1 does (a NumPy version of these rules reproduced its predictions on all runs above):

- Scores are stored as float32 (this did not change any result here).
- If the feature has any NaN anywhere in the training data, it scans "missing right" first, then "missing left". Otherwise only "missing left".
- A candidate replaces the current best if its score is higher. On an exact tie it replaces only if its key is smaller, where key = feature index, plus $2^{31}$ if the default is left. So on ties: lower feature wins, and "right" beats "left".
- The "present vs missing" threshold is `max_present + (abs(max_present) + 1e-6)` in float32, missing right.
</details>

<details>
<summary>Hint: why sample weights touch min_child_weight</summary>

`min_child_weight` is checked on the weighted $H$. With `scale_pos_weight=99`, a child with one positive at $p=0.5$ already has $H \approx 25$.
</details>

## Check

Measured with a reference implementation:

- **Task 3**, simple version (try both directions only when the node has NaN for that feature, keep the first best, default left otherwise): on 3 of the 6 (seed, depth) runs, train and test probabilities matched xgboost within `1e-6`. On the other three, one or more rows differed: one test row by `4e-4` (seed 0, depth 3), one test row by `1e-3` (seed 0, depth 6), and 464 test rows by up to `0.06` plus training rows by up to `0.045` (seed 2, depth 6). The cause is a tie between the two directions. Either the node has no NaN for that feature, or its NaN rows carry almost no gradient (late in boosting, already well fitted), so both directions score the same. xgboost then picks "missing right"; the simple version picked left. Those rows land in different leaves, and every later tree sees different gradients.
- **Task 5**, with the tie rules: train and test probabilities match within `1e-6` for all three seeds and both depths (measured below `2e-7`). In these runs the scan order and the key rule were what mattered; rounding scores to float32 made no difference.
- **Task 4**, test PR-AUC (test prevalence about 0.11):

| Seed | Learned direction | Always left | Mean imputation |
| --- | --- | --- | --- |
| 0 | 0.731 | 0.707 | 0.733 |
| 1 | 0.600 | 0.592 | 0.608 |
| 2 | 0.686 | 0.663 | 0.688 |

  The learned direction beats "always left" every time. Mean imputation does as well here, because a filled-in mean is a single exact value a tree can isolate with two cuts. Do not generalise "imputation is fine" from this; it depends on the data.

- **Task 6**: your predictions match xgboost within `2e-6` (measured up to `6e-7`), and xgboost's two weighting routes agree exactly.
- **Task 8**, measured:

| `scale_pos_weight` | PR-AUC, seeds 0/1/2 | Mean predicted probability / test prevalence |
| --- | --- | --- |
| 1 | 0.52 / 0.72 / 0.70 | 0.010 / 0.009, 0.010 / 0.011, 0.008 / 0.011 |
| 10 | 0.42 / 0.59 / 0.58 | 1.7 to 3.7 times the prevalence |
| 99 | 0.47 / 0.59 / 0.54 | 3.3 to 6.8 times the prevalence |

  Reweighting did not improve PR-AUC on this data; it lowered it on every seed. It reliably inflated probabilities. Dividing the odds by $k$ overcorrected: the mean dropped to about 0.004 to 0.007. To get usable probabilities, recalibrate on a validation split instead.

- **Base score trap**: with `scale_pos_weight=10` and no `base_score`, xgboost 3.4.1 chose 0.169, not the weighted positive rate 0.101. Always set it when comparing.

## Say it in plain English

1. How does XGBoost decide where a missing value goes, and why is that better than filling it with zero?
2. A colleague says "the data is 1% positive, so set `scale_pos_weight=99`". What do you ask them, and what do you warn them about?

## Common mistakes

- Converting NaN to 0 before training. In xgboost, 0 is a value, not missing (for dense input).
- Learning a direction during training but sending NaN somewhere else at prediction.
- Reading inflated probabilities from a reweighted model as failure rates.
- Comparing PR-AUC without printing prevalence, or from one seed with 50 positives.
- Imputing with statistics computed on the full dataset instead of the training split.

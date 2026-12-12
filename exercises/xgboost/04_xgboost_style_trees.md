# 04 XGBoost-style trees

## Goal

Build trees from per-row gradients $g$ and hessians $h$, with XGBoost's leaf weight, gain, `reg_lambda`, `gamma`, `min_child_weight`, `max_depth` and `learning_rate`. Do squared error first, then logistic loss. Match the `xgboost` library to a stated tolerance and know exactly where and why it differs.

Read "Introduction to Boosted Trees" in the XGBoost documentation first.

## The idea

At round $t$ the model has margin $F(x)$. Add a tree $f$. Expand the loss to second order around the current margin:

$$\sum_i \left[ g_i f(x_i) + \tfrac{1}{2} h_i f(x_i)^2 \right] + \gamma T + \tfrac{1}{2} \lambda \sum_j w_j^2,$$

with $g_i = \partial L / \partial F$, $h_i = \partial^2 L / \partial F^2$, $T$ leaves, and leaf weights $w_j$. Rows in leaf $j$ all get $w_j$, so with $G_j = \sum g_i$ and $H_j = \sum h_i$ over the leaf, each leaf contributes $G_j w_j + \frac{1}{2}(H_j + \lambda) w_j^2$. Minimise:

$$w_j^* = -\frac{G_j}{H_j + \lambda}, \qquad \text{objective} = -\frac{1}{2} \sum_j \frac{G_j^2}{H_j + \lambda} + \gamma T.$$

So $G^2/(H+\lambda)$ is a node's "score". Splitting a node into L and R improves the objective by

$$\text{Gain} = \frac{1}{2}\left[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma.$$

This is a Newton step per leaf. Plain gradient boosting (03) only uses $g$; the hessian tells each leaf how far to step.

| Loss | $g$ | $h$ |
| --- | --- | --- |
| Squared error $\frac{1}{2}(y-F)^2$ | $F - y$ | $1$ |
| Logistic, $p = \sigma(F)$, $y \in \{0,1\}$ | $p - y$ | $p(1-p)$ |

For logistic loss the model works in log-odds (margin) space and converts with the sigmoid at the end.

What each parameter does:

- `reg_lambda` ($\lambda$): added to $H$ in every weight and score. Shrinks leaf weights toward 0, most for leaves with small $H$.
- `gamma` ($\gamma$): minimum improvement a split must bring. Prunes weak splits.
- `min_child_weight`: each child must have $H \ge$ `min_child_weight`. For squared error $h=1$, so it is a minimum row count. For logistic, $h = p(1-p) \le 0.25$, so it is much stricter: at $p = 0.01$ a child needs about 100 rows to reach $H = 1$. Remember this for Bosch.
- `max_depth`: hard limit on depth.
- `learning_rate` ($\eta$): multiplies the leaf weights after the tree is built. Gains and the choice of splits do not see it.
- `reg_alpha` ($\alpha$): L1 on weights. Replace $G$ by $T_\alpha(G) = \text{sign}(G)\max(|G|-\alpha, 0)$ in both the weight and the score.

### What xgboost actually does (measured with xgboost 3.4.1)

These details decide whether you match:

1. **No factor 1/2 in code.** The split score is $G_L^2/(H_L+\lambda) + G_R^2/(H_R+\lambda) - G^2/(H+\lambda)$. This is the `gain` in `get_dump(with_stats=True)`, and the value `gamma` is compared against. Implementing the documented formula with the 1/2 makes `gamma` twice as strong and does not match.
2. **Prune after growing.** The tree is grown with any split whose score is above a tiny epsilon ($10^{-6}$). Then a pruner walks bottom-up: a node whose two children are both leaves is turned back into a leaf if its score is below `gamma`; repeat upward. A weak split survives if a split below it is strong. Pre-pruning (refusing the split during growth) gives different trees.
3. **Split condition is `x < threshold`**, threshold at the midpoint of neighbouring values (01 used `<=`).
4. **`base_score`.** In xgboost 3.x the default is estimated from the data: the mean of `y` for `reg:squarederror`, the positive rate for `binary:logistic` (stored as a probability; the starting margin is its logit). Pass `base_score` explicitly in every comparison.
5. **float32.** Features, thresholds, gradients and predictions are float32 inside xgboost. Expect agreement around `1e-5` relative, not `1e-12`.

## Setup

```python
from sklearn.datasets import make_friedman1, make_classification
# squared error
X, y = make_friedman1(n_samples=2000, n_features=5, noise=1.0, random_state=0)
X_te, y_te = make_friedman1(n_samples=1000, n_features=5, noise=1.0, random_state=1)
# logistic
Xc, yc = make_classification(n_samples=3000, n_features=8, n_informative=5,
                             weights=[0.9], flip_y=0.02, random_state=0)
Xc_tr, yc_tr, Xc_te, yc_te = Xc[:2000], yc[:2000], Xc[2000:], yc[2000:]
```

Reference model for the comparison (change one parameter at a time):

```python
xgb.XGBRegressor(tree_method="exact", n_estimators=50, max_depth=3, learning_rate=0.3,
                 reg_lambda=1.0, reg_alpha=0.0, gamma=0.0, min_child_weight=1.0,
                 subsample=1.0, colsample_bytree=1.0, base_score=float(y.mean()))
```

`XGBClassifier` takes the same arguments; use `base_score=float(yc_tr.mean())`. `tree_method="exact"` is still supported in 3.4.1 and enumerates every threshold, like your code.

Code in `work/xgb_tree.py`, checks in `work/check_04.py`.

## Tasks

1. **Gradients.** Write `grad_hess_squared(y, F)` and `grad_hess_logistic(y, F)`. Check both against central finite differences of the loss (step `1e-5`, agreement to `1e-6`).
2. **Split search on (g, h).** Adapt `best_split` from 01: sort by $x$, cumulative sums of $g$ and $h$ give $G_L, H_L$ for every cut, $G_R = G - G_L$, $H_R = H - H_L$. Score every valid cut with the unhalved formula. Valid means a real gap between neighbouring values and $H_L, H_R \ge$ `min_child_weight`. Return score, threshold (midpoint), and stats.
3. **Grow.** Recursive, as in 01. A node is a leaf at `max_depth` or when the best score is not above `1e-6`. Store each node's score and its weight $-G/(H+\lambda)$ times $\eta$, even for internal nodes (pruning needs it).
4. **Prune.** After growing, post-order: if both children are leaves and the node's score $<$ `gamma`, make the node a leaf.
5. **Boost.** Start every row at the base margin. Each round: compute $g, h$ from the current margin, grow and prune a tree, add its output to the margin.
6. **Sanity link to 03.** Squared error with `reg_lambda=0`, `gamma=0`, `min_child_weight=1`, $\eta=0.1$, depth 3, 100 trees must reproduce your 03 booster and sklearn's `GradientBoostingRegressor` (difference below `1e-9`). With $h=1$ and $\lambda=0$, the score is $G^2/n$ and the weight is the mean residual: the same tree as 01.
7. **First xgboost check, one stump.** `max_depth=1`, `n_estimators=1`, otherwise the reference settings. Read the booster with `m.get_booster().get_dump(dump_format="json", with_stats=True)[0]`. You should see split `f3`, `split_condition` about `0.5567276`, `gain` about `14415.87`, leaves about `-0.73267` and `0.88453`. Reproduce all four.
8. **Squared error, full check.** Reference settings, then one change at a time: `max_depth=6`, `reg_lambda=10`, `min_child_weight=20`, `learning_rate=0.05`, `gamma` in 1, 5, 20. Compare `predict` on train and on `X_te`.
9. **Logistic.** Base margin $\log(b/(1-b))$ with $b$ = `base_score`. Compare `predict_proba(X)[:, 1]` with your sigmoid output for the same list of changes plus `max_depth=6, n_estimators=100`.
10. **Break it on purpose.** Put the 1/2 back into the score, or prune during growth, and rerun with `gamma=5`. Record how far off you are. This is the evidence for "what xgboost actually does".
11. **Optional: `reg_alpha`.** Add $T_\alpha$ and check `reg_alpha` in 5 and 50.

<details>
<summary>Hint: tie between features (one test row off by about 1)</summary>

Sometimes two features split the node's rows into exactly the same two groups. Their gains are equal in exact arithmetic but differ in the last bits of your float64 sums. Training predictions agree, but a test row can fall between the two thresholds. xgboost keeps the lower feature index on ties. Accept a new feature only if its score beats the best by a small relative margin, for example `score > best * (1 + 1e-9)`. Rounding scores to float32 before comparing also works.
</details>

<details>
<summary>Hint: comparing to xgboost output</summary>

`predict` returns float32. Cast to float64 before subtracting. For one tree at a time use `booster.predict(xgb.DMatrix(X), iteration_range=(k, k + 1), output_margin=True)` and subtract the base margin; this finds the first tree where you diverge.
</details>

<details>
<summary>Hint: why the stump check is worth the time</summary>

It isolates the formula from the boosting loop. If the stump matches and 50 trees do not, the bug is in the loop (base margin, gradients recomputed each round, eta), not in the split.
</details>

## Check

Measured between a NumPy reference implementation and xgboost 3.4.1 on the data and settings above:

| Case | Max abs difference measured | Tolerance to aim for |
| --- | --- | --- |
| Squared error, all 8 settings in task 8, train and test predictions | below `1.5e-5` (targets range about 0 to 30) | `1e-4` |
| Logistic, all settings in task 9, probabilities | below `2e-7` | `1e-6` |
| `reg_alpha` 5 and 50 (squared error) | below `1e-5` | `1e-4` |
| Documented 1/2 in the score, `gamma=5` | about 2 | fails |
| Pre-pruning, `gamma=5` | about 1 | fails |
| Strict `>` between features with no tie margin (depth 3, 50 trees) | one test row off by about 1 | fails on test only |

Run time for 50 trees of depth 3 on 2000 rows was under a second; depth 6 about 1 to 2 seconds.

Where you will not match exactly, and that is fine: the last float32 digits, and ties broken by a different rule. Anything larger is a bug.

## Say it in plain English

1. Why does XGBoost need the hessian when plain gradient boosting does not?
2. Read the gain formula aloud and say what each of the three fractions and the $\gamma$ mean.
3. Why is `min_child_weight=1` mild for regression and strict for a rare-event classifier?

## Common mistakes

- Multiplying $g$ and $h$ (or the gain) by $\eta$. Only the leaf weights get $\eta$.
- Forgetting to recompute $g$ and $h$ from the updated margin every round.
- Using $p$ instead of the margin as the running prediction in logistic boosting.
- Leaving `base_score` at its default and starting your model at 0 or 0.5.
- Applying `min_child_weight` to row counts instead of hessian sums. It only coincides for squared error.
- Pruning with the halved gain, or during growth (see "What xgboost actually does").

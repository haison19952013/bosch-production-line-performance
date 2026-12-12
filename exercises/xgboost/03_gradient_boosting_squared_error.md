# 03 Gradient boosting with squared error

## Goal

Build gradient boosting for regression from your tree in 01: start from a constant, fit each new tree to the residuals, add it with a learning rate. Match `sklearn.ensemble.GradientBoostingRegressor` exactly, then study learning rate against number of trees.

## The idea

Boosting builds an additive model

$$F_M(x) = F_0 + \eta \sum_{m=1}^{M} f_m(x),$$

where each $f_m$ is a small tree and $\eta$ is the learning rate (also called shrinkage, or `eta` in XGBoost).

For squared error, $F_0$ is the mean of $y$. Then, for $m = 1..M$:

```
r = y - F            # residuals of the current model
f_m = fit_tree(X, r, max_depth)
F = F + eta * f_m(X)
```

Why residuals? Take the loss $L = \frac{1}{2}(y - F)^2$ for one row. Its derivative with respect to the prediction is

$$g = \frac{\partial L}{\partial F} = F - y = -r.$$

So the residual is the negative gradient. Fitting a tree to the residuals and stepping by $\eta$ is gradient descent in function space: each tree is the step direction, restricted to functions a tree can express. For other losses you replace $r$ by $-g$ and keep the same loop. That is "gradient boosting".

A forest averages independent deep trees to cut variance. Boosting adds dependent shallow trees to cut bias: each tree corrects what the previous ones got wrong. That is also why boosting can overfit as you add trees, and a forest mostly cannot.

The learning rate trades steps for smoothness. A small $\eta$ takes many small steps: you need more trees, but the path is less greedy and usually generalises a little better. A large $\eta$ fits quickly and overfits early.

## Setup

```python
from sklearn.datasets import make_friedman1
X, y = make_friedman1(n_samples=2000, n_features=5, noise=1.0, random_state=0)
X_va, y_va = make_friedman1(n_samples=1000, n_features=5, noise=1.0, random_state=1)
```

Code in `work/boost.py`, checks in `work/check_03.py`. Reuse your tree from 01 unchanged.

## Tasks

1. **Boosting loop.** `fit_gb(X, y, n_trees, learning_rate, max_depth)` returning the initial constant and the list of trees. `predict_gb` adds them up.
2. **Track curves.** During fitting, record training MSE and validation MSE after every tree. Update validation predictions incrementally (add $\eta f_m(X_{va})$ each round); do not recompute the full sum each time.
3. **Check against sklearn.** `GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=0)`. Compare validation predictions. Leave `criterion` at its default; in scikit-learn 1.10 passing it raises a deprecation warning and it has no effect.
4. **Learning rate against trees.** Run these settings and plot train and validation MSE against number of trees on one figure per setting (or one figure with several lines). Save to `work/figures/03_lr_curves.png`.
   - $\eta = 1.0$, 100 trees, depth 3
   - $\eta = 0.3$, 100 trees, depth 3
   - $\eta = 0.1$, 300 trees, depth 3
   - $\eta = 0.03$, 300 trees, depth 3
   - $\eta = 0.1$, 300 trees, depth 6
5. **Read the curves.** For each setting, report the best validation MSE and the number of trees where it happens.
6. **Gradient view.** Replace `r = y - F` by `r = -g` where `g` is computed by a separate function `grad_squared_error(y, F)`. Results must not change. You will swap in a different gradient in 04.

<details>
<summary>Hint: why your tree from 01 works unchanged</summary>

The tree does not care what the target is. Fitting to `r` instead of `y` is just a different `y` argument. Each leaf predicts the mean residual of its rows.
</details>

<details>
<summary>Hint: matching sklearn</summary>

sklearn also starts from the mean of `y` and its trees split on squared error with midpoint thresholds and `<=`. With `subsample=1.0` (the default) there is no randomness that affects the result on tie-free data. If you do not match to `1e-9`, check the initial constant and that you multiply the tree output, not the residuals, by the learning rate.
</details>

## Check

- Task 3: maximum absolute difference to sklearn below `1e-9` on validation predictions. Measured: about `7e-15`.
- Task 5, measured with a reference implementation:

| Setting | Best validation MSE | At tree |
| --- | --- | --- |
| $\eta=1.0$, depth 3 | about 3.1 | about 37, then it rises |
| $\eta=0.3$, depth 3 | about 1.74 | 100 (still falling) |
| $\eta=0.1$, depth 3 | about 1.55 | about 280 |
| $\eta=0.03$, depth 3 | about 2.08 | 300 (far from done) |
| $\eta=0.1$, depth 6 | about 1.89 | about 110 |

Your numbers should agree to two decimals if task 3 passes, because the algorithm is deterministic. The noise variance is 1, so 1.5 is close to the floor.

Note the depth-6 run: training MSE falls to about 0.06 while validation is worse than depth 3. Deeper trees capture interactions faster but also fit noise faster.

## Say it in plain English

1. Explain boosting in three sentences to someone who knows random forests.
2. Explain why "fit the residuals" and "follow the negative gradient" are the same thing here, and why the second phrasing is the one that generalises.

## Common mistakes

- Fitting the next tree to `y` instead of the residual.
- Applying the learning rate to the residual target instead of the tree's output. For squared error it gives the same trees scaled, but it breaks as soon as the loss changes.
- Starting from zero instead of the mean. It works but wastes the first trees on the intercept, and it will not match sklearn.
- Choosing the number of trees by looking at the validation curve and then reporting that same validation score as the final result. Pick on validation, report on a separate test set.
- Reading "train MSE keeps falling" as progress. Watch validation.

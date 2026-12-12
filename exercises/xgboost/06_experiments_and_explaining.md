# 06 Experiments and explaining

## Goal

Use your own XGBoost-style booster (04 and 05) to see what each hyperparameter does, one at a time, over three seeds. Then practise explaining XGBoost aloud. This is the week 3 "Practice" and "Interview" item, done on your own code first. Repeat the sweeps with the real `xgboost` later if you want timing on larger data.

## The idea

Change one hyperparameter, hold the rest at a baseline, repeat over three seeds, and look at both training and validation loss. Training loss tells you how much the parameter restrains the fit. Validation loss tells you whether that restraint helps. Three seeds tell you which differences are noise.

Group the parameters by what they act on:

| Acts on | Parameters | Pushes toward |
| --- | --- | --- |
| Tree size | `max_depth`, `gamma`, `min_child_weight` | fewer, larger leaves |
| Leaf values | `reg_lambda`, `reg_alpha`, `learning_rate` | smaller steps |
| Ensemble | `n_estimators` together with `learning_rate` | more, smaller steps |

`gamma` and `min_child_weight` both stop splits, but on different scales: `gamma` on the gain, `min_child_weight` on the hessian sum. Since the hessian depends on the loss and on how confident the model already is, `min_child_weight` means different things for regression and for rare-event classification.

## Setup

```python
X, y = make_classification(n_samples=3000, n_features=10, n_informative=5, n_redundant=2,
                           weights=[0.9], flip_y=0.03, random_state=seed)
X_tr, y_tr, X_va, y_va = X[:2000], y[:2000], X[2000:], y[2000:]
```

Seeds 0, 1, 2. Baseline: logistic loss, `max_depth=3`, `reg_lambda=1`, `gamma=0`, `min_child_weight=1`, `learning_rate=0.3`, 50 trees, `base_score` = training positive rate. Metrics: `sklearn.metrics.log_loss` on train and validation, `average_precision_score` (PR-AUC) on validation, fit time, and the number of leaves per tree (count only leaves reachable from the root after pruning).

Put the sweep code in `work/sweep_06.py`. One run of the baseline takes about a second with a vectorised split search. The four sweeps below were about 40 seconds in total for the reference implementation; the learning-rate sweep about 40 seconds more.

## Tasks

1. **Harness.** `run(seed, **overrides)` returns train log loss, validation log loss, validation PR-AUC, fit seconds, mean leaves per tree. Keep everything else fixed.
2. **Sweeps.** Three seeds each, plot mean and min/max across seeds against the parameter value, one figure per parameter in `work/figures/06_<param>.png`:
   - `max_depth`: 1, 2, 3, 6, 10
   - `reg_lambda`: 0, 1, 10, 100
   - `gamma`: 0, 1, 5, 20
   - `min_child_weight`: 0, 1, 5, 20, 50
3. **Learning rate against trees.** $\eta$ in 1.0, 0.3, 0.1, 0.03, 300 trees each, depth 3. Plot validation log loss against number of trees, one line per $\eta$. Report the best validation loss and the tree count where it happens, per seed.
4. **Explain each plot** in two sentences under the figure (in a notebook or a markdown note in `work/`): what changed in the trees, and what changed in validation loss.
5. **Optional: compare with xgboost.** Rerun one sweep with `xgboost.XGBClassifier(tree_method="exact", ...)`. The curves should coincide with yours (04 showed agreement within `1e-6` per prediction). Compare fit times.
6. **Optional: link to Bosch.** On the Bosch sample, compute the hessian $p(1-p)$ at the base rate of about 0.0058. How many rows does a child need to reach `min_child_weight=1` in the first round?

<details>
<summary>Hint: counting leaves after pruning</summary>

If pruning just marks a node as a leaf, its old children are still in your node list but unreachable. Count leaves by walking from the root.
</details>

<details>
<summary>Hint: plotting three seeds</summary>

Collect results in an array of shape `(n_values, 3)`. Plot the mean with a line and `fill_between` the min and max. Use a log x-axis for `reg_lambda` (replace 0 by a small value and label it).
</details>

## Check

Measured with a reference implementation, means over seeds 0 to 2:

| Setting | Train log loss | Validation log loss | Validation PR-AUC |
| --- | --- | --- | --- |
| Baseline | 0.080 | 0.200 | 0.744 |
| `max_depth=1` | 0.188 | 0.219 | 0.666 |
| `max_depth=2` | 0.127 | 0.196 | 0.740 |
| `max_depth=10` | 0.010 | 0.225 | 0.756 |
| `reg_lambda=0` | 0.072 | 0.208 | 0.737 |
| `reg_lambda=10` | 0.108 | 0.190 | 0.747 |
| `reg_lambda=100` | 0.158 | 0.202 | 0.726 |
| `gamma=5` | 0.149 | 0.193 | 0.738 |
| `gamma=20` | 0.194 | 0.218 | 0.687 |
| `min_child_weight=20` | 0.134 | 0.199 | 0.726 |
| `min_child_weight=50` | 0.208 | 0.237 | 0.613 |

What to see in your plots:

- Training loss moves monotonically with every parameter: down with depth, up with `reg_lambda`, `gamma` and `min_child_weight`.
- Validation loss has a shallow minimum in the middle for each one. The best values here sit near depth 2 to 3, `reg_lambda` around 10, `gamma` around 1 to 5.
- Validation log loss and PR-AUC can disagree: depth 10 has the worst log loss of the depth sweep and the best PR-AUC. Log loss punishes overconfident probabilities; PR-AUC only looks at ranking. Know which one you are tuning for.
- Learning rate (best validation loss, mean of three seeds, tree count per seed): $\eta=1.0$ about 0.205 at 5 to 10 trees; $\eta=0.3$ about 0.187 at 9 to 51 trees; $\eta=0.1$ about 0.187 at 33 to 141 trees; $\eta=0.03$ about 0.188 at 115 to 298 trees. Dividing $\eta$ by about 3 multiplies the trees needed by about 3, for the same or slightly better loss. $\eta=1$ is clearly worse.

If your numbers are within about 0.005 of these, your implementation agrees with the reference.

## Explain XGBoost in 3 minutes

Record yourself, no notes. Cover, in this order: what a boosted ensemble is; what one round does (g and h, grow a tree, leaf weights, shrink by $\eta$); how a split is chosen (the gain formula, in words); the regularisation knobs and what each restrains; missing values; and when you would not use it. Listen back and cut every sentence that does not carry information.

## Interview questions

For each, what a good answer covers. Write your own answers; do not look for them here.

1. **Why XGBoost instead of a neural network on Bosch-like data?** Tabular, heterogeneous, sparse features; native missing-value handling; strong results with little tuning; fast training on modest hardware; per-feature importance as a starting point. Also when a neural net would win.
2. **What does the hessian buy you?** Newton step per leaf; step size adapts to curvature; same code for any twice-differentiable loss; what happens where $h$ is tiny.
3. **Walk through the gain formula.** The three score terms, $\lambda$ in the denominators, $\gamma$ as a split price; the 1/2 that the documented formula has and the code does not.
4. **`gamma` versus `min_child_weight` versus `max_depth`.** Which scale each acts on; post-pruning; why `min_child_weight` is strict for rare positives.
5. **Learning rate and number of trees.** The trade-off, why both are tuned together, early stopping on a time-based validation split.
6. **How does XGBoost handle missing values?** Learned default direction per split; what it means when missingness is informative; why you should not fill NaN with 0.
7. **Should you use `scale_pos_weight` for a 0.58% positive rate?** Effect on g and h; inflated probabilities; ranking metrics may not improve; recalibration; how you would decide.
8. **Random forest versus gradient boosting.** Variance versus bias, deep versus shallow trees, parallel versus sequential, which overfits as trees are added.
9. **Why are trees insensitive to feature scaling?** Splits depend only on the order of values, so any monotone transform gives the same partitions; the gain uses $g$ and $h$, never $x$ itself. Contrast with linear models and neural nets.
10. **What goes wrong with feature importance on anonymised, correlated features?** Split-count versus gain importance, correlated features sharing credit, why you cannot claim physical causes.

## Common mistakes

- Changing two parameters at once and crediting one of them.
- One seed per setting, then reading a 0.005 difference as a result.
- Tuning on the validation split and reporting the same split as the final score.
- Treating "fewer leaves" as the goal. The goal is validation performance at a cost you can afford.

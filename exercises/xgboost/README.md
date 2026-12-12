# Gradient-boosted trees from scratch

A hands-on path from a single regression tree to an XGBoost-style booster, written with NumPy only. It covers week 3 of the plan: gradient and hessian, gain, `lambda`, `alpha`, `gamma`, `min_child_weight`, `max_depth`, learning rate against number of trees, and missing values.

You write every model yourself. scikit-learn and xgboost appear only to generate data and to check your results.

## The ladder

```
decision tree  ->  random forest  ->  gradient boosting  ->  XGBoost-style trees
(01)               (02)               (03)                   (04, 05)
one tree,          many deep trees,   many shallow trees,    same as boosting, but
greedy splits      averaged           each fits what the     splits and leaf values
                   (less variance)    others got wrong       come from g and h, with
                                      (less bias)            regularization built in
```

Each step reuses the one before. The split search you write in 01 is the core of 04. Exercise 06 uses your 04/05 code to run experiments and practise explaining.

## Order and time

| File | Topic | Time |
| --- | --- | --- |
| [01_decision_stump_and_tree.md](01_decision_stump_and_tree.md) | Best split, recursion, check against sklearn | 3 to 4 h |
| [02_random_forest.md](02_random_forest.md) | Bootstrap, random feature subsets, out-of-bag error | 2 h |
| [03_gradient_boosting_squared_error.md](03_gradient_boosting_squared_error.md) | Fit trees to residuals, learning rate | 2 h |
| [04_xgboost_style_trees.md](04_xgboost_style_trees.md) | g and h, leaf weight, gain, regularization, logistic loss, match xgboost | 5 to 6 h |
| [05_missing_values_and_imbalance.md](05_missing_values_and_imbalance.md) | Default directions, `scale_pos_weight`, PR-AUC | 3 h |
| [06_experiments_and_explaining.md](06_experiments_and_explaining.md) | One-parameter sweeps over 3 seeds, interview practice | 3 to 4 h |

Do them in order. Do not skip the checks: an implementation that "looks right" but does not match the reference is the normal state, and finding why is most of the learning.

## Setup

Run everything from the repo root.

```bash
mkdir -p exercises/xgboost/work/figures
uv run python -c "import numpy, sklearn, xgboost; print(numpy.__version__, sklearn.__version__, xgboost.__version__)"
```

The guides were checked with numpy 2.5.5, scikit-learn 1.10.0 and xgboost 3.4.1.

Conventions:

- Your code lives in `exercises/xgboost/work/`. A layout that works: `tree.py`, `forest.py`, `boost.py`, `xgb_tree.py` for the models, plus one `check_0N.py` script per exercise.
- Run scripts with `uv run python exercises/xgboost/work/check_01.py`. Python puts the script's folder on the import path, so `from tree import ...` works inside `work/`.
- Save plots to `exercises/xgboost/work/figures/` with `matplotlib` (use `matplotlib.use("Agg")` so nothing tries to open a window).
- Inside your models: NumPy only. No `sklearn`, no `xgboost`, no `pandas`.
- Set seeds explicitly (`np.random.default_rng(seed)`, `random_state=seed`).
- Keep the datasets at the sizes given. A plain NumPy implementation of each step runs in seconds at those sizes. If yours takes minutes, your split search is not vectorised.
- `data/` and large files are git-ignored; `work/` is yours to keep or ignore.

## How each file is laid out

Goal, the idea in a few paragraphs, setup, numbered tasks, hints (folded, open only when stuck), a check with a stated tolerance, a "say it in plain English" prompt, and common mistakes. The guides give formulas and pseudocode, never full solutions.

## What you will be able to explain afterwards

- How a tree finds the best split of one feature in one sorted pass, and why that is $O(n \log n)$ per feature.
- Why averaging many deep, decorrelated trees reduces variance, and what out-of-bag error is.
- Why boosting fits each new tree to the residuals, and why residuals are the negative gradient of squared error.
- What the gradient $g$ and hessian $h$ are for squared error and logistic loss, and why XGBoost needs $h$.
- The leaf weight $w = -G/(H+\lambda)$ and the split gain formula, term by term.
- What `max_depth`, `min_child_weight`, `reg_lambda`, `reg_alpha`, `gamma`, `learning_rate` and `n_estimators` each do to the trees, and which ones interact.
- Where XGBoost's own code differs from the textbook formula (the factor 1/2 on gain, pruning after growth).
- How XGBoost learns a default direction for missing values.
- What `scale_pos_weight` does to $g$ and $h$, and why it inflates predicted probabilities.

## Link to the Bosch project

Bosch parts fail at about 0.58%, most measurements are missing, and missingness itself carries information about the route a part took. Exercises 04 and 05 are the mechanics behind the choices you will make there: leave NaN as NaN, think hard before reweighting classes, and judge models with PR-AUC, not accuracy.

## Reading

From the official XGBoost documentation: "Introduction to Boosted Trees" (the math of 04), "Parameters" (names and defaults) and "Notes on Parameter Tuning" (for 06). Read "Introduction to Boosted Trees" before 04.

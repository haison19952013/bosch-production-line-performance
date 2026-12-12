# 03. ROC and precision-recall curves

## Goal

Build the ROC curve, ROC-AUC, the precision-recall (PR) curve and average precision (AP) from scratch, with correct tie handling. Match sklearn exactly. Be able to say what a single point on each curve means.

## Setup

Create `exercises/metrics/work/ex03.py`. Reuse the sorted-cumsum sweep from exercise 02.

Every point on both curves is one decision rule: **flag every part with score at or above t**. Moving t down flags more parts.

- ROC point: (FPR, TPR) = (share of good parts flagged, share of failures caught).
- PR point: (recall, precision) = (share of failures caught, share of flagged parts that really fail).

A tiny example with ties, to work by hand first:

```python
y     = np.array([0,   0,   1,   1,   0,   1  ])
score = np.array([0.1, 0.4, 0.4, 0.8, 0.8, 0.9])
```

## Tasks

1. **By hand.** For the tiny example, list each distinct threshold from high to low and write TP, FP, TPR, FPR, precision. Then compute ROC-AUC by counting pairs: for every (failure, pass) pair, score 1 if the failure ranks higher, 0.5 if tied, 0 if lower. Divide by the number of pairs.
2. Write `roc_points(y, score) -> (fpr, tpr, thresholds)`. Start the curve at (0, 0) with threshold `np.inf`, then one point per distinct score, highest first.
3. Write `roc_auc_trapezoid(y, score)`: area under your ROC points with the trapezoid rule. Write it yourself; do not call `np.trapezoid` or `sklearn.metrics.auc`.
4. Write `roc_auc_rank(y, score)`: the probability that a random failure scores higher than a random pass, ties counting one half. Do a pairwise version for small data, then an O(n log n) version with ranks.
5. Write `pr_points(y, score) -> (precision, recall, thresholds)`, one point per distinct score.
6. Write `average_precision(y, score)` the way sklearn defines it: a step sum, `AP = sum over thresholds of (R_k - R_{k-1}) * P_k`, with R_0 = 0. No interpolation.
7. Compute the trapezoid area under your PR points as well, and compare with AP. They are not the same number.
8. Plot both curves for `make_scores(100_000, 0.006, 2.0, seed=0)` side by side. On the ROC plot draw the diagonal (random model). On the PR plot draw a horizontal line at the prevalence (also the random model; exercise 04 shows why). Mark the point for threshold 2.0 on both. Save to `work/figures/03_roc_pr.png`.

<details><summary>Hint for task 2</summary>

After the descending sort and cumsum, keep only the last index of each tie group (exercise 02, task 7). TPR = TP / P, FPR = FP / N. Prepend 0 to both and `np.inf` to thresholds.
</details>

<details><summary>Hint for task 4 (rank version)</summary>

Rank all scores together, ascending, with tied scores sharing their average rank (`scipy.stats.rankdata` does this by default; scipy ships with sklearn). Then `AUC = (sum of failure ranks - P*(P+1)/2) / (P*N)`. This is the Mann-Whitney U statistic divided by P*N.
</details>

<details><summary>Hint for task 6</summary>

Recall only increases when a tie group contains at least one failure. A group with only passes adds zero area but lowers precision for the next group. Ties are handled by grouping, exactly as in the ROC sweep.
</details>

## Check

Tiny example: ROC-AUC = 7/9 = 0.7778, AP = 0.7556. Your pair count from task 1 should give 7 out of 9 pairs.

Random check: for seeds 0 to 19, generate `make_scores(3000, 0.02, 1.5, seed)` and test three versions of the score: raw, `np.round(score, 1)` and `np.round(score, 0)` (heavy ties). On all 60 cases your code should match sklearn to 1e-12:

- `roc_points` vs `sklearn.metrics.roc_curve(y, score, drop_intermediate=False)`: same length, same fpr, tpr and thresholds. The first sklearn threshold is `inf`.
- `roc_auc_trapezoid` and `roc_auc_rank` vs `roc_auc_score`.
- `pr_points` vs `precision_recall_curve(y, score)`, after you reverse your arrays. sklearn returns thresholds in increasing order and appends one extra point, precision 1 and recall 0, with no threshold. So `len(precision) == len(thresholds) + 1`.
- `average_precision` vs `average_precision_score`.

In the reference run the largest difference over all 60 cases was about 2e-16.

AP and the PR trapezoid on `make_scores(3000, 0.02, 1.5, seed=0)`:

| Score | AP (sklearn) | Trapezoid under PR points |
|---|---|---|
| raw | 0.2510 | 0.2460 |
| rounded to 1 decimal | 0.2398 | 0.2442 |

So the trapezoid can be above or below AP. Linear interpolation between PR points has no meaning as a decision rule, which is why sklearn uses the step sum.

Note on defaults: `roc_curve` drops points that do not change the curve's shape unless you pass `drop_intermediate=False` (on the 3,000-row example: 106 points instead of 3,001). The area is the same either way.

## One point in plain numbers

`make_scores(100_000, 0.006, 2.0, seed)`, threshold 2.0 (verified for seeds 0 to 2):

- About 2,520 to 2,580 parts flagged out of 100,000.
- About 285 to 300 of the 600 failures caught: TPR about 0.47 to 0.50.
- About 2,240 to 2,280 good parts flagged: FPR about 0.023.
- Precision about 0.11: roughly 1 real failure per 9 inspections.
- ROC-AUC about 0.92, AP about 0.17 to 0.19 for the whole curve.

The ROC point (0.023, 0.48) looks excellent. The PR point (0.48, 0.11) shows the cost: nine false alarms per catch. Same rule, same parts.

## Say it in plain English

1. "ROC-AUC is 0.92." Explain what that number means using one failed part and one good part.
2. Explain one point on the PR curve to a line engineer as "if we inspect everything above this score, then ...".
3. Why does the ROC point at threshold 2.0 look good while the PR point looks poor? Which one matters to the person doing inspections?
4. Why is AP a step sum and not a trapezoid?

<details><summary>Model answer for question 1 (read after writing yours)</summary>

If I pick one part that failed and one that passed at random, the model gives the failed part the higher score 92% of the time. It says nothing about how many good parts sit above any threshold, so it hides the false alarm load when failures are rare.
</details>

## Common mistakes

- One point per row instead of one per distinct score. With ties this gives a different curve and a different area.
- Using `score > t` in one place and `score >= t` in another.
- Forgetting the (0, 0) start of the ROC curve, which drops the first trapezoid.
- Computing PR-AUC with `sklearn.metrics.auc(recall, precision)` and calling it AP. It is a different number.
- Forgetting that sklearn's `precision_recall_curve` output is in increasing-threshold order and has one more precision value than thresholds.
- Calling ROC-AUC "accuracy over all thresholds". It is a ranking probability.

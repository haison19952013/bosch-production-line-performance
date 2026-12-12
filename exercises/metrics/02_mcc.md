# 02. Matthews correlation coefficient (MCC)

## Goal

Implement MCC from the four counts. Understand why it is 0 for a constant predictor. Sweep thresholds fast, find the best-MCC threshold, and compare MCC with F1 and accuracy on rare-failure data.

## Setup

Create `exercises/metrics/work/ex02.py`. Reuse `counts` from `ex01` and `make_scores` from `common`.

The formula:

```
MCC = (TP*TN - FP*FN) / sqrt((TP+FP) * (TP+FN) * (TN+FP) * (TN+FN))
```

The four factors under the root are: number flagged, number of real failures, number of real passes, number not flagged.

## Tasks

1. Write `mcc(tp, fp, fn, tn)`. When the denominator is 0, return 0.0. Make it work on scalars and on NumPy arrays of counts (you need arrays in task 4).
2. Run it on the running example from exercise 01 (TP 4, FP 16, FN 2, TN 978).
3. **Constant predictors.** Compute MCC for "flag nothing" and "flag everything" on the same 1,000 parts. Then answer on paper: which factor in the denominator is zero in each case? Why does 0 make sense as the value? (Think of MCC as the Pearson correlation between two 0/1 columns. What is the correlation with a column that never changes?)
4. **Fast threshold sweep.** Generate `y, score = make_scores(100_000, 0.006, 2.0, seed=0)`. A part is flagged when `score >= t`. Compute TP, FP, FN, TN for every distinct score as threshold, in O(n log n), without a Python loop over thresholds. Then compute MCC, F1 and accuracy as arrays.
5. Find the threshold with the best MCC, the best F1 and the best accuracy. For each, record the threshold, the number of parts flagged and the MCC. Repeat for seeds 0, 1, 2.
6. Plot MCC, F1 and accuracy against threshold on one figure (accuracy on a second y-axis, or in a second panel). Add a horizontal line at the all-pass accuracy, 0.994. Save to `work/figures/02_mcc_vs_threshold.png`.
7. **Ties.** Round the scores to one decimal (`np.round(score, 1)`) and rerun the sweep. Your sweep must still give one row per distinct score, and the best MCC must still match sklearn at that threshold.
8. **Overflow.** Compute the denominator with `np.int64` counts TP = 3,000, FP = 7,000, FN = 3,800, TN = 1,170,000 (the scale of the full Bosch training table). Compare with the same product in float64.

<details><summary>Hint for task 4</summary>

Sort parts by score, highest first (`np.argsort(-score, kind="stable")`). Then `np.cumsum(y_sorted)` is TP if you flag the top 1, top 2, and so on. FP is the cumsum of `1 - y_sorted`. FN = P - TP and TN = N - FP.
</details>

<details><summary>Hint for task 7</summary>

With ties, "flag the top k" is not a valid threshold when part k and part k+1 have the same score: `score >= t` flags both or neither. Keep only the last position of each group of equal scores: the indices where `np.diff(sorted_scores) != 0`, plus the final index.
</details>

<details><summary>Hint for task 8</summary>

NumPy integer arrays wrap around silently on overflow. A NumPy integer scalar warns, but an array does not. Cast counts to float before multiplying.
</details>

## Check

- Running example: MCC = 0.35887 (to 5 places). Must equal `sklearn.metrics.matthews_corrcoef(y_true, y_pred)` to 1e-12.
- Flag nothing and flag everything: MCC = 0.0. sklearn also returns 0.0.
- Sweep: for the best-MCC threshold `t`, your MCC must equal `matthews_corrcoef(y, score >= t)` to 1e-12. Do the same check at 10 random thresholds from your sweep.

Expected numbers with `make_scores(100_000, 0.006, 2.0, seed)` (600 failures):

| Seed | Best MCC | Its threshold | Parts flagged | Best accuracy | All-pass accuracy |
|---|---|---|---|---|---|
| 0 | 0.268 | 2.62 | 604 | 0.99415 | 0.9940 |
| 1 | 0.255 | 2.56 | 663 | 0.99412 | 0.9940 |
| 2 | 0.261 | 2.72 | 434 | 0.99414 | 0.9940 |

Expect the best MCC in roughly 0.25 to 0.27. The best-F1 threshold was the same as the best-MCC threshold for seeds 0 and 1, and close for seed 2 (2.64 vs 2.72). The best-accuracy threshold flags only 30 to 110 parts and beats "flag nothing" in the fourth decimal.

Fixed thresholds, seed 0:

| Threshold | MCC | F1 | Accuracy |
|---|---|---|---|
| 0 | 0.074 | 0.023 | 0.505 |
| 1 | 0.141 | 0.060 | 0.842 |
| 2 | 0.224 | 0.183 | 0.974 |
| 3 | 0.261 | 0.238 | 0.9936 |
| 4 | 0.106 | 0.029 | 0.9941 |

Overflow: the true product is about 9.39e19. The int64 result is a wrong number about 1.71e18 (int64 tops out at about 9.22e18).

## What to notice

- Accuracy is almost flat near 0.994 for every threshold above 3. It cannot tell a useful model from a useless one.
- MCC and F1 peak in nearly the same place here. They differ in what they ignore: F1 never looks at TN, MCC uses all four cells.
- At threshold 3, MCC is 0.261 for seed 0 and 0.183 for seed 1. Same model, same signal, different draw. With 600 failures, MCC at one threshold is noisy. Exercise 06 puts a number on that.

## Say it in plain English

1. Explain MCC to a process engineer in two sentences, without the formula.
2. Why does a model that never flags anything get MCC 0, while its accuracy is 99.4%?
3. Why choose MCC over F1 for a headline threshold metric? Give one honest weakness of MCC too.

<details><summary>Model answer for question 1 (read after writing yours)</summary>

MCC measures how well the flag agrees with the real outcome, on a scale from -1 to 1, where 0 means "no better than a fixed rule" and 1 means "every flag is right and every failure is flagged". It counts false alarms and misses on both classes, so it cannot be gamed by flagging nothing.
</details>

## Common mistakes

- Returning NaN when the denominator is 0. sklearn returns 0, and your sweep must too, or `argmax` breaks.
- Sweeping over `np.linspace(0, 1, 100)` thresholds. You miss the optimum and the scores need not be in [0, 1]. Sweep over the distinct scores.
- Treating `score > t` and `score >= t` as the same. With ties they differ. This repo's convention is `>=`.
- Integer overflow in the denominator on the full dataset.
- Picking the best-MCC threshold on the test set and reporting the MCC there. That is optimistic. Exercise 05 measures by how much.

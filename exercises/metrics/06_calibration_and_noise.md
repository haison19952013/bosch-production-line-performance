# 06. Calibration, downsampling and noise

## Goal

Check whether a score can be read as a probability. See what training on downsampled passes does to it, and fix it with one line. Put a confidence interval on PR-AUC and on recall at an alert rate when you only have about 1,000 failures.

## Setup

Create `exercises/metrics/work/ex06.py`. This exercise needs features and a model, so use this generator (true failure probability is known, prevalence about 0.56%):

```python
def make_data(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    logit = -6.3 + 1.2 * X[:, 0] + 0.8 * X[:, 1] - 0.5 * X[:, 2]
    p_true = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < p_true).astype(int)
    return X, y, p_true
```

Train on `make_data(300_000, seed)`, test on `make_data(300_000, seed + 50)`, seeds 0, 1, 2. Use `LogisticRegression(max_iter=1000)`.

Two definitions:

- **Brier score**: mean of (predicted probability - outcome) squared. Lower is better. It mixes ranking quality and calibration.
- **Reliability curve**: bin parts by predicted probability; in each bin, plot mean prediction (x) against the observed failure rate (y). A calibrated model sits on the diagonal.

## Tasks

### Part A: calibration

1. Write `brier(y, p)` and check it against `sklearn.metrics.brier_score_loss(y, p)`.
2. Write `reliability(y, p, n_bins=10)` with **quantile** bins: edges at the 0%, 10%, ..., 100% quantiles of `p`, so each bin holds about the same number of parts. Return the observed rate and the mean prediction per bin.
3. Try equal-width bins on [0, 1] as well. Count the non-empty bins. Why are equal-width bins a poor choice at 0.6% prevalence?
4. Train the model on all training rows ("full"). Compute Brier and AP on test, and the reliability curve.

### Part B: downsampling

5. Downsample the training set: keep every failure, keep each pass with probability `w = 0.1` (use `np.random.default_rng(seed)`). Train a second model on it ("ds"). What is the failure rate in the downsampled set?
6. Compare "full" and "ds" on test: mean predicted probability, Brier, AP, and the reliability curve. Plot both curves plus the diagonal on log-log axes. Save to `work/figures/06_reliability.png`.
7. **Derive the correction.** Downsampling passes by w multiplies the odds of failure by 1/w. Show that the corrected probability is `p = p_s / (p_s + (1 - p_s) / w)`, where `p_s` is the ds model's output. Equivalently, `logit(p) = logit(p_s) + log(w)`.
8. Apply the correction. Check the logit identity numerically. Recompute mean prediction, Brier, AP and the reliability curve. Add the corrected curve to the plot.

### Part C: bootstrap intervals

9. Take `y, score = make_scores(170_000, 0.006, 2.0, seed=0)` (1,020 failures). Compute AP and recall at a 1% alert rate.
10. Bootstrap: draw 500 resamples of rows with replacement (`rng.integers(0, n, n)`), recompute both metrics each time, and take the 2.5% and 97.5% quantiles. Do it with resample seeds 0, 1, 2.
11. Sanity-check the width: generate 200 independent test sets, `make_scores(170_000, 0.006, 2.0, 100 + k)`, compute AP and recall on each, and take the same quantiles. Is the bootstrap interval about as wide?
12. Repeat task 10 for AP with `make_scores(17_000, 0.006, 2.0, seed=0)` (about 100 failures).

<details><summary>Hint for task 2</summary>

`edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))`, then `np.searchsorted(edges[1:-1], p, side="right")` gives each part a bin from 0 to n_bins - 1. This matches sklearn's quantile strategy exactly on this data.
</details>

<details><summary>Hint for task 7</summary>

Before downsampling, the odds of failure for a given x are p / (1 - p). After keeping only a share w of passes, failures stay and passes shrink by w, so the odds become p / (w (1 - p)). Solve for p.
</details>

<details><summary>Hint for task 10</summary>

Each resample of 170,000 rows needs a fresh sort for AP. 500 resamples of both metrics took about 20 seconds in the reference run. Do not start with 10,000.
</details>

## Check

Part A, B (seeds 0 to 2):

| Quantity on test | Full | Downsampled | Corrected |
|---|---|---|---|
| Mean predicted probability | 0.0056 to 0.0058 | 0.045 to 0.046 | 0.0055 to 0.0056 |
| Brier | 0.0054 to 0.0056 | 0.0106 to 0.0110 | same as full to about 1e-5 |
| AP | 0.072 to 0.077 | same as corrected | 0.072 to 0.077 |

- Test prevalence is 0.0056 to 0.0058. The downsampled training set has a failure rate of about 0.053 to 0.054.
- Brier with the true probabilities is the same as "full" to about 1e-5. The full model is as calibrated as it can be.
- The correction leaves the ranking unchanged, so AP of "ds" and "corrected" is identical. Downsampling cost almost nothing in ranking (AP differs from "full" by at most 0.0003) and doubled the Brier score.
- `logit(p) - logit(p_s) - log(w)` should be 0 to about 1e-15.
- `brier` must match `brier_score_loss` to 1e-12. Your quantile `reliability` must match `sklearn.calibration.calibration_curve(y, p, n_bins=10, strategy="quantile")` to 1e-12.
- Seed 0, top decile: "ds" predicts 0.22 on average, the observed failure rate is 0.034, "corrected" predicts 0.031.
- Equal-width bins on the "full" model left only 7 of 10 bins non-empty in the reference run, with about 99.6% of parts in the first bin.

Pass `n_bins` and `strategy` to `calibration_curve` explicitly. In sklearn 1.10 the defaults emit a FutureWarning: they will change to `'cube_root'` and `'quantile'` in 1.12.

Part C:

| Data | Estimate | 95% bootstrap interval (resample seeds 0 to 2) |
|---|---|---|
| 1,020 failures, AP | 0.178 | about 0.153 to 0.205 |
| 1,020 failures, recall at 1% | 0.314 | about 0.285 to 0.340 |
| 102 failures, AP | 0.272 | about 0.18 to 0.37 |

The 200 independent test sets gave AP 0.183 to 0.228 and recall 0.313 to 0.367 (2.5% to 97.5% quantiles). Widths match the bootstrap (about 0.045 to 0.05 for both). The centres differ: a bootstrap interval is centred on the one sample you have, which here happened to be on the low side.

## Say it in plain English

1. What does "the model is calibrated" mean for a line engineer reading a score of 0.03?
2. You trained on a 10% sample of passed parts. What happens to the predicted probabilities, and how do you fix it? Does it change which parts are flagged at a fixed alert rate?
3. "PR-AUC is 0.18." Say it with an interval, and say what the interval means.
4. Why is an interval on 100 failures nearly useless for comparing two models that differ by 0.02 in AP?

<details><summary>Model answer for question 2 (read after writing yours)</summary>

Keeping only 10% of passes makes failures look ten times more common to the model, so every predicted probability is too high: about 4.5% on average instead of 0.56%. The ranking does not change, so a top-k% alert list is the same, but any threshold based on probability, such as a cost rule, is wrong until you apply p = p_s / (p_s + (1 - p_s) / 0.1).
</details>

## Common mistakes

- Equal-width reliability bins on rare-event probabilities. Nearly everything lands in the first bin.
- Judging calibration on the downsampled validation set. Always check on data with the real prevalence.
- Fixing downsampling by recalibrating on the training set. Use the closed form, or fit a calibrator on held-out data.
- Bootstrapping AP with few failures and quoting the interval to three decimals.
- Treating a bootstrap interval as an interval for "the next month". It covers resampling noise only, not drift over time. Time-based splits test drift.

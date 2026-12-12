# 04. The prevalence experiment

## Goal

Hold the model and the signal fixed. Change only how rare failures are. Watch which metrics move. Prove to yourself that a random model's PR-AUC equals the prevalence.

## Setup

Create `exercises/metrics/work/ex04.py`. Reuse `make_scores` and your functions from exercises 02 and 03 (for speed you may use sklearn's `roc_auc_score` and `average_precision_score` here, since you already matched them).

In `make_scores`, passes always score N(0, 1) and failures N(2, 1). So the score distribution of each class is identical in every run. Only the mix changes. This is the cleanest way to isolate prevalence.

## Predict first

Before you run anything, write in `work/answers.md` your guess for each cell. Use "up", "down" or "flat" as prevalence goes from 50% to 0.6%.

| Metric | 50% | 5% | 0.6% |
|---|---|---|---|
| ROC-AUC | | | |
| PR-AUC (AP) | | | |
| Best MCC over thresholds | | | |
| Accuracy at threshold 1.0 | | | |
| Accuracy of "flag nothing" | | | |

## Tasks

1. For prevalence in (0.5, 0.05, 0.006) and seeds 0, 1, 2, generate `make_scores(200_000, prevalence, 2.0, seed)`. Compute the five metrics in the table. Print a table of the mean over seeds, with min and max.
2. Plot each metric against prevalence (log x-axis), one line per metric, error bars from the three seeds. Save to `work/figures/04_prevalence.png`.
3. **Random scorer.** Replace the score with `np.random.default_rng(seed + 100).random(n)`. Compute ROC-AUC and AP at each prevalence. Compare AP with the prevalence.
4. **Derive it.** Show on paper that at a fixed threshold, precision = TPR * P / (TPR * P + FPR * N). TPR and FPR depend only on the two score distributions, which you held fixed. So what must happen to precision as N / P grows from 1 to about 166?
5. Use task 4 to explain task 3: for a random scorer TPR = FPR at every threshold. What is precision then, at every threshold? What is AP?
6. Optional. Repeat with `sklearn.datasets.make_classification(n_samples=200_000, n_features=10, n_informative=4, n_redundant=0, weights=[1 - prevalence], flip_y=0, class_sep=1.0, random_state=seed)` and a `LogisticRegression` trained on the first half, scored on the second. Compare how stable the results are across seeds with your Gaussian version.

<details><summary>Hint for task 1 (accuracy at a fixed threshold)</summary>

Accuracy = prevalence * TPR + (1 - prevalence) * (1 - FPR). At 0.6% prevalence the second term is almost all of it.
</details>

<details><summary>Hint for task 6</summary>

Each `random_state` in `make_classification` draws a new problem: new cluster centres and a new geometry. So the signal is not held fixed across seeds. Compare like with like (same seed across prevalences) or stay with the Gaussian generator.
</details>

## Check

Reference run, `make_scores(200_000, prevalence, 2.0, seed)` for seeds 0 to 2 (ranges over seeds):

| Metric | 50% | 5% | 0.6% |
|---|---|---|---|
| ROC-AUC | 0.921 to 0.922 | 0.921 to 0.922 | 0.916 to 0.921 |
| AP | 0.921 to 0.922 | 0.533 to 0.546 | 0.182 to 0.190 |
| Best MCC | 0.682 to 0.684 | 0.492 to 0.504 | 0.255 to 0.261 |
| Accuracy at threshold 1.0 | 0.841 to 0.842 | 0.842 | 0.841 to 0.842 |
| Accuracy of "flag nothing" | 0.500 | 0.950 | 0.994 |
| Random scorer AP | 0.498 to 0.500 | 0.0496 to 0.0502 | 0.0060 to 0.0061 |
| Random scorer ROC-AUC | 0.499 to 0.501 | 0.498 to 0.501 | 0.502 to 0.509 |

The theoretical ROC-AUC for these distributions is Phi(2 / sqrt 2) = 0.9214. Your values should be within about 0.006 of it.

On the optional `make_classification` task, the reference run gave ROC-AUC from 0.73 to 0.90 and AP at 0.6% from 0.03 to 0.25 across seeds 0 to 2. That spread comes from a new problem per seed, not from prevalence.

## What to notice

- ROC-AUC does not move. TPR is computed only among failures and FPR only among passes, so the class mix never enters.
- AP falls from 0.92 to about 0.19. The model did not get worse. The same FPR now means far more false alarms per failure.
- Best MCC also falls, from 0.68 to 0.26. It depends on prevalence too.
- Accuracy at a fixed threshold is flat at 0.84, while "flag nothing" climbs to 0.994. At 0.6% the useless rule beats the real model on accuracy by 15 points.
- The ROC-AUC spread across seeds is wider at 0.6% (0.916 to 0.921) than at 50%. Only 1,200 failures go into the estimate.

## Say it in plain English

1. Why does ROC-AUC barely change when failures get 80 times rarer, while PR-AUC collapses?
2. A colleague says "our PR-AUC of 0.19 is bad; the paper we read got 0.6". What do you ask first?
3. Why must every PR-AUC you report come with the prevalence next to it?

<details><summary>Model answer for question 1 (read after writing yours)</summary>

ROC-AUC compares failures only with passes in pairs, so it does not care how many of each there are. PR-AUC asks "of what we flag, how much is real", and when good parts outnumber failures 166 to 1, even a small false alarm rate swamps the real failures. The model is the same; the job got harder.
</details>

## Common mistakes

- Changing `sep` or the model while changing prevalence. Then you cannot tell which change caused what.
- Reading AP = 0.19 at 0.6% prevalence as "bad". The random baseline is 0.006, so it is about 30 times better than chance.
- Comparing PR-AUC across datasets or time periods with different failure rates as if it were the same scale.
- Concluding ROC-AUC is "wrong". It answers a ranking question correctly. It just does not answer the false alarm question.

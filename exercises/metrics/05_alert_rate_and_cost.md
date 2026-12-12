# 05. Alert rate, lift and expected cost

## Goal

Turn a score into a decision the line can act on. Measure recall and precision when the team can inspect only a fixed share of parts. Put a cost on false alarms and misses, choose the threshold on validation, report on test, and measure how much a test-tuned threshold flatters you.

## Setup

Create `exercises/metrics/work/ex05.py`. Reuse `make_scores` and your exercise 02 sweep.

Two ways to turn scores into flags:

- **Fixed alert rate**: the inspection team can check k% of parts. Flag the top k% by score, whatever the scores are.
- **Threshold by cost**: flag when `score >= t`, with t chosen to make the expected cost lowest.

Illustrative costs (not Bosch numbers): a false alarm costs 10 (an unneeded inspection), a missed failure costs 500 (a bad part reaches the customer).

## Tasks

1. Write `recall_at_rate(y, score, rate)` and `precision_at_rate(y, score, rate)`. Inspect the top `k = ceil(rate * n)` parts.
2. Write `lift_at_rate`: precision at the rate divided by the prevalence. It says how many times richer in failures the inspected pile is than a random pile of the same size.
3. For `make_scores(100_000, 0.006, 2.0, seed)` with seeds 0 to 2, compute recall, precision and lift at rates 0.5%, 1% and 5%. Plot recall against alert rate from 0.1% to 20% (log x) with the random-inspection line (recall = rate). Save to `work/figures/05_recall_at_rate.png`.
4. Write `total_cost(tp, fp, fn, tn, cost_fp, cost_fn)` and apply it to your sweep arrays to get cost at every threshold. Also compute the two trivial rules: flag nothing (cost = 500 * failures) and flag everything (cost = 10 * passes).
5. **Validation, then test.** For seed s in 0, 1, 2: validation is `make_scores(100_000, 0.006, 2.0, 10 + s)`, test is `make_scores(100_000, 0.006, 2.0, 20 + s)`. Choose the threshold with minimum cost on validation. Report the cost of that threshold on test. Separately, find the minimum-cost threshold on test itself and its cost.
6. **How much does test tuning flatter you?** Repeat task 5 for 200 pairs: validation seed `1000 + r`, test seed `5000 + r`, r = 0 to 199. For each pair compute the relative gap `(honest_test_cost - test_tuned_cost) / honest_test_cost`. Do the same for MCC: best MCC on test minus MCC on test at the validation-chosen threshold. Do it for n = 20,000 (about 120 failures) and n = 100,000 (600 failures). Report the mean, median and the share of pairs where the gap is positive. Plot a histogram of the gaps to `work/figures/05_optimism.png`.
7. **Compare with `src/metrics.py`.** Now read `src/metrics.py`. Compare your `recall_at_rate`, `precision_at_rate`, best-MCC and best-cost functions with its `recall_at_rate`, `precision_at_rate`, `best_mcc_threshold` and `best_cost_threshold` on the task 3 and task 5 data. Then answer: how does `src` handle ties at the top-k boundary? Why can `best_cost_threshold` return `inf`, and what rule does that mean?

<details><summary>Hint for task 1</summary>

`np.argsort(-score, kind="stable")[:k]` gives the top k. Use `np.ceil`, then `int`. Decide what you do when several parts tie at the cut; write it down.
</details>

<details><summary>Hint for task 5</summary>

The sweep from exercise 02 gives TP, FP, FN, TN for every threshold at once. Cost is a vector; `argmin` picks the threshold. Then count on test with `score_test >= t_val`.
</details>

<details><summary>Hint for task 6</summary>

The test-tuned cost is the minimum over all thresholds on test, so it can never be above the honest cost. The gap is never negative. What you measure is its size.
</details>

## Check

Fixed alert rate, `make_scores(100_000, 0.006, 2.0, seed)`, seeds 0 to 2 (600 failures, prevalence 0.006):

| Alert rate | Parts inspected | Failures caught | Recall | Precision | Lift |
|---|---|---|---|---|---|
| 0.5% | 500 | 137 to 146 | 0.23 to 0.24 | 0.27 to 0.29 | 46 to 49 |
| 1% | 1,000 | 191 to 196 | 0.32 to 0.33 | 0.19 to 0.20 | 32 to 33 |
| 5% | 5,000 | 350 to 378 | 0.58 to 0.63 | 0.070 to 0.076 | 12 to 13 |

Your functions should match `src.metrics.recall_at_rate` and `precision_at_rate` to 1e-12 on this data (in task 7, not before).

Cost, task 5 (costs 10 and 500):

| s | Validation threshold | Test cost at that threshold | Test-tuned cost |
|---|---|---|---|
| 0 | 1.65 | 164,490 | 163,400 |
| 1 | 1.77 | 154,870 | 146,780 |
| 2 | 1.61 | 161,740 | 159,480 |

Flag nothing costs 300,000 on every test set; flag everything costs 994,000. The chosen thresholds flag about 4,000 to 6,000 parts per 100,000.

Optimism, task 6 (200 pairs):

| n | Failures | Mean cost gap | Median | 90th percentile | Mean MCC gap | Pairs with MCC gap > 0 |
|---|---|---|---|---|---|---|
| 20,000 | 120 | 5.5% | 4.6% | 10% | 0.042 | 99% |
| 100,000 | 600 | 1.9% | 1.6% | 3.5% | 0.013 | 100% |

Your numbers should be close to these if you use the same seeds. The point: tuning on test makes the result look better almost every time, and more so with fewer failures.

Your best-MCC and best-cost thresholds should equal the ones from `src.metrics` (same threshold, same value to 1e-9).

## A useful fact to check later

If the scores are calibrated probabilities, the cost-optimal rule is "flag when p >= cost_fp / (cost_fp + cost_fn)" = 10 / 510, about 0.0196. In a reference check with true probabilities on 1,000,000 parts, the empirical best threshold was 0.019 to 0.021, and using 0.0196 cost less than 0.5% more. This only works for calibrated scores; exercise 06 shows how downsampling breaks calibration.

## Say it in plain English

1. "Recall at 1% alert rate is 0.32." Say what that means for the inspection team in one sentence, using numbers per 100,000 parts.
2. Explain lift to a manager who knows nothing about ML.
3. Why must the threshold be chosen on validation and the result reported on test? Give the size of the effect you measured.
4. The cost figures are made up. Why is the exercise still worth doing, and what would you ask the plant for?

<details><summary>Model answer for question 1 (read after writing yours)</summary>

If the team inspects the 1,000 highest-scored parts out of every 100,000, they find about 195 of the roughly 600 failures, about one in three. Random inspection of 1,000 parts would find about 6.
</details>

## Common mistakes

- Reporting precision at an alert rate without saying the rate. Both depend on it.
- Using `rate * n` without rounding up and getting k = 0 on small data.
- Choosing the threshold on test, or on the same data the model was trained on.
- Carrying the validation alert rate to test when what you fixed was a threshold, or the other way round. Decide which one the plant will actually fix and evaluate that.
- Reading the cost of one test set as exact. With 600 failures, one extra missed part moves the cost by 500.

# 01 Decision stump and regression tree

## Goal

Build a regression tree with NumPy: first the best split of one feature, then a full tree with `max_depth` and `min_samples_leaf`. Match `sklearn.tree.DecisionTreeRegressor` exactly.

## The idea

A regression tree cuts the feature space into boxes and predicts the mean of the training targets in each box. It builds the boxes greedily: at each node, try every feature and every threshold, keep the cut that lowers the squared error the most, then repeat on each side.

For a node with targets $y_1..y_n$, the squared error around the mean is

$$\text{SSE} = \sum_i y_i^2 - \frac{(\sum_i y_i)^2}{n}.$$

Split into left (L) and right (R). The $\sum y_i^2$ term is the same before and after, so the reduction in SSE is

$$\Delta = \frac{S_L^2}{n_L} + \frac{S_R^2}{n_R} - \frac{S^2}{n}, \quad S_L = \sum_{i \in L} y_i.$$

Maximising $\Delta$ is the same as maximising variance reduction. You only need sums and counts.

That is why one sorted pass is enough. Sort the node's rows by feature $x_j$. If the split is "first $k$ sorted rows go left", then $S_L$ is the cumulative sum at position $k$ and $n_L = k$. One `np.cumsum` gives you every candidate at once.

Pseudocode for one feature in one node:

```
order = argsort(x)
xs, ys = x[order], y[order]
S_L = cumsum(ys)[:-1]          # left sums for k = 1..n-1
n_L = 1..n-1 ;  S_R = S - S_L ;  n_R = n - n_L
score = S_L^2/n_L + S_R^2/n_R
valid = (xs[k-1] < xs[k])  and  n_L >= min_leaf  and  n_R >= min_leaf
best k = argmax(score where valid)
threshold = (xs[k-1] + xs[k]) / 2
```

The `valid` mask matters: you cannot cut between two equal values.

## Setup

```python
from sklearn.datasets import make_friedman1
X, y = make_friedman1(n_samples=2000, n_features=5, noise=1.0, random_state=0)
X_te, y_te = make_friedman1(n_samples=1000, n_features=5, noise=1.0, random_state=1)
```

Features are uniform on [0, 1], so there are no ties. Put your code in `work/tree.py` and the checks in `work/check_01.py`.

## Tasks

1. **Loop version first.** Write `best_split_slow(x, y, min_leaf)` that tries every threshold with a Python loop and computes $\Delta$ directly. It is your ground truth for task 2.
2. **Vectorised version.** Write `best_split(x, y, min_leaf)` following the pseudocode. Return `(delta, threshold)` and `(-inf, None)` if no valid split exists. Check it gives the same answer as task 1 on 20 random small arrays (n between 5 and 50), including arrays with repeated values.
3. **Stump.** Loop over features, keep the best. On the setup data the best root split is feature 3 at about 0.5567. Confirm with `DecisionTreeRegressor(max_depth=1)` (`tree_.feature[0]`, `tree_.threshold[0]`).
4. **Recursion.** Write `fit(X, y, max_depth, min_samples_leaf)` that grows the tree depth-first. A node becomes a leaf when depth reaches `max_depth`, when it has fewer than `2 * min_samples_leaf` rows, or when no split has positive gain. Store nodes in flat lists or arrays (feature, threshold, left child, right child, value). Rows with `x <= threshold` go left, as in sklearn.
5. **Predict.** Walk each row from the root to a leaf. A Python loop over rows is fine at this size. Optional: predict level by level with index arrays.
6. **Check against sklearn** for `(max_depth, min_samples_leaf)` in `(1, 1), (3, 1), (5, 20), (8, 5)`. Compare predictions on train and test, and node counts (`tree_.node_count`).
7. **Push it until it breaks.** Try `max_depth=12, min_samples_leaf=1`. Training predictions still match. Test predictions do not. Explain why (see the check).
8. **Timing.** Print fit time. Depth 8 should take well under a second.

<details>
<summary>Hint: tie handling inside one feature</summary>

`argmax` returns the first maximum, which is the smallest threshold. That is what sklearn does within one feature. You do not need anything special.
</details>

<details>
<summary>Hint: comparing gains across features</summary>

Keep a feature only if its gain is strictly greater than the current best. Start the best at a tiny positive number, not zero, so a node with constant `y` stays a leaf.
</details>

<details>
<summary>Hint: passing rows down</summary>

Pass an index array `idx` of the rows in the current node, not copies of `X`. Split it with a boolean mask: `idx[mask]`, `idx[~mask]`.
</details>

<details>
<summary>Hint: the min_samples_leaf mask</summary>

`n_L = np.arange(1, n)` lines up with `cumsum(ys)[:-1]`. Mask with `(n_L >= min_leaf) & (n - n_L >= min_leaf)`.
</details>

## Check

- Task 6: maximum absolute difference between your predictions and sklearn's below `1e-9` on train and test, and identical node counts. Measured: about `1e-14`.
- Task 7: at depth 12 your training predictions still match to `1e-9`, but a few hundred of 1000 test predictions differ. sklearn trained with `random_state=1` and `random_state=2` also disagrees with `random_state=0` on a similar number of test rows. The cause is ties: in a node with two or three rows, many features separate the rows equally well, so several splits have exactly the same gain. sklearn breaks the tie by visiting features in a random order. Your tree breaks it by feature index. Both are correct; they generalise differently.

Write down the root split, the depth-3 node count, and your fit time.

## Say it in plain English

Explain to a non-ML colleague, in four sentences, how a tree decides where to cut and why it only needs sums and counts.

## Common mistakes

- Allowing a cut between equal values. The threshold then sends both to the same side and the counts are wrong.
- Off-by-one between `cumsum` and the counts. Test on `y = [0, 0, 10, 10]` where the answer is obvious.
- Using `<` in predict when you trained with `<=` (or the reverse). Training predictions will still match; test ones will not.
- Re-sorting the full `X` at every node instead of only the node's rows.
- Taking the midpoint after sorting `x` but forgetting to sort `y` with the same order.

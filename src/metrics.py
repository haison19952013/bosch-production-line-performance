"""Rare-event metrics: thin helpers around scikit-learn.

Use sklearn directly for PR-AUC (`average_precision_score`; `average_precision` here gives the same
value faster, for loops with many calls), MCC at a threshold
(`matthews_corrcoef`) and the confusion matrix. This module adds only what sklearn lacks:
recall or precision at a fixed alert rate, and the best threshold by MCC or by cost.

Convention: a part is flagged when ``score >= threshold``. Pick thresholds on validation
data and report them on test. Always report prevalence next to these numbers.
"""

import numpy as np
from sklearn.metrics import roc_curve


def _counts_by_threshold(y, score):
    """tp, fp, fn, tn and the threshold, for every threshold (first one flags nothing)."""
    y = np.asarray(y).astype(int)
    fpr, tpr, thr = roc_curve(y, score, drop_intermediate=False)
    n_pos, n_neg = y.sum(), len(y) - y.sum()
    tp, fp = tpr * n_pos, fpr * n_neg
    return thr, tp, fp, n_pos - tp, n_neg - fp


def best_mcc_threshold(y, score) -> tuple[float, float]:
    """Threshold that maximises MCC, and that MCC."""
    thr, tp, fp, fn, tn = _counts_by_threshold(y, score)
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.divide(tp * tn - fp * fn, denom, out=np.zeros_like(denom), where=denom > 0)
    i = int(np.argmax(mcc))
    return float(thr[i]), float(mcc[i])


def best_cost_threshold(y, score, cost_fp: float, cost_fn: float) -> tuple[float, float]:
    """Threshold with the lowest total cost, and that cost. May be inf: flag nothing."""
    thr, tp, fp, fn, tn = _counts_by_threshold(y, score)
    cost = fp * cost_fp + fn * cost_fn
    i = int(np.argmin(cost))
    return float(thr[i]), float(cost[i])


def cost_at(y, score, threshold: float, cost_fp: float, cost_fn: float) -> float:
    """Total cost: each false alarm costs ``cost_fp``, each missed failure ``cost_fn``."""
    y = np.asarray(y).astype(bool)
    flag = np.asarray(score) >= threshold
    return float((flag & ~y).sum() * cost_fp + (~flag & y).sum() * cost_fn)


def _caught_in_top(y, score, rate: float):
    y = np.asarray(y).astype(bool)
    k = int(np.ceil(rate * len(y)))
    top = np.argsort(-np.asarray(score, dtype="float64"), kind="stable")[:k]
    return int(y[top].sum()), k


def recall_at_rate(y, score, rate: float) -> float:
    """Share of all failures caught when inspecting the top ``rate`` of parts."""
    caught, _ = _caught_in_top(y, score, rate)
    return caught / int(np.sum(y))


def precision_at_rate(y, score, rate: float) -> float:
    """Share of the inspected top ``rate`` of parts that really fail."""
    caught, k = _caught_in_top(y, score, rate)
    return caught / k


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    """PR-AUC, equal to scikit-learn's ``average_precision_score`` (ties included) but faster.

    Only the failures are sorted: with few of them, counting the rows at or above each failure's
    score is cheaper than sorting every row.
    """
    pos = np.sort(score[y == 1])
    counts = np.bincount(np.searchsorted(pos, score, side="right"), minlength=len(pos) + 1)
    at_or_above = np.cumsum(counts[::-1])[::-1][1:]
    failures_at_or_above = len(pos) - np.searchsorted(pos, pos, side="left")
    return float(np.mean(failures_at_or_above / at_or_above))

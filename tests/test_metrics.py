import numpy as np
import pytest
from sklearn.metrics import average_precision_score, matthews_corrcoef

from src import metrics as m
from src.metrics import average_precision


def make(n=400, rate=0.1, seed=3):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < rate).astype(int)
    return y, rng.normal(size=n) + 2.0 * y


def test_best_mcc_threshold_matches_brute_force_with_sklearn():
    y, s = make()
    thr, best = m.best_mcc_threshold(y, s)
    brute = max(matthews_corrcoef(y, (s >= t).astype(int)) for t in np.unique(s))
    assert best == pytest.approx(brute)
    assert matthews_corrcoef(y, (s >= thr).astype(int)) == pytest.approx(best)


def test_best_mcc_is_zero_when_all_scores_tie():
    y = np.array([1, 0, 1, 0])
    assert m.best_mcc_threshold(y, np.full(4, 0.5))[1] == 0.0


def test_cost_at_and_best_cost_threshold():
    y = np.array([1, 0, 0, 1])
    s = np.array([0.9, 0.8, 0.1, 0.2])
    # threshold 0.5 flags parts 0 and 1: one false alarm (10) and one miss (500)
    assert m.cost_at(y, s, 0.5, cost_fp=10, cost_fn=500) == 510
    thr, cost = m.best_cost_threshold(y, s, cost_fp=10, cost_fn=500)
    assert cost == m.cost_at(y, s, thr, 10, 500)
    assert cost <= 510


def test_best_cost_threshold_can_flag_nothing():
    y = np.array([1, 0, 0, 0])
    s = np.array([0.1, 0.9, 0.8, 0.7])  # a wrong scorer: flagging only adds cost
    thr, cost = m.best_cost_threshold(y, s, cost_fp=100, cost_fn=1)
    assert np.isinf(thr) and cost == 1


def test_recall_and_precision_at_rate():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    s = np.array([0.9, 0.1, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.05])
    assert m.recall_at_rate(y, s, 0.1) == 0.5  # top 1 part holds one of two failures
    assert m.precision_at_rate(y, s, 0.1) == 1.0
    assert m.recall_at_rate(y, s, 1.0) == 1.0


def test_average_precision_equals_sklearn_with_ties():
    rng = np.random.default_rng(2)
    y = (rng.random(3000) < 0.05).astype(int)
    for score in (rng.random(3000), rng.integers(0, 12, 3000) / 12, np.zeros(3000)):
        assert average_precision(y, score) == pytest.approx(average_precision_score(y, score))

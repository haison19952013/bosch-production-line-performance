import numpy as np

from src.fold_report import time_block_interval


def test_time_block_interval_is_wide_when_the_gain_comes_from_one_period():
    rng = np.random.default_rng(0)
    n = 20_000
    t = np.arange(n) / n
    y = (rng.random(n) < 0.05).astype(int)
    b = rng.random(n)
    steady = b + 0.3 * y
    burst = np.where(t < 0.05, b + 2 * y, b)  # the same kind of gain, in one of 20 periods only
    low, high = time_block_interval(y, steady, b, t, reps=100)
    assert 0 < low < high
    low, _ = time_block_interval(y, burst, b, t, reps=100)
    assert low <= 0.001


def test_time_block_interval_of_equal_scores_is_zero():
    rng = np.random.default_rng(1)
    y, p = (rng.random(2000) < 0.1).astype(int), rng.random(2000)
    assert time_block_interval(y, p, p, np.arange(2000), reps=20) == (0.0, 0.0)

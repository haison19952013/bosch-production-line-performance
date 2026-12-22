import numpy as np
import pytest

from src.operating_point import flag_top, match_mean, time_batches, trailing_failure_rate


def test_trailing_rate_ignores_labels_that_are_not_known_yet():
    t_max = np.array([1.0, 2.0, 3.0, 9.5, 11.0])
    y = np.array([0, 1, 0, 1, 1])
    # at time 10 with a delay of 1, only parts finished before 9 have a label
    assert trailing_failure_rate(t_max, y, now=10, delay=1, window=100) == pytest.approx(1 / 3)
    changed = np.array([0, 1, 0, 0, 0])
    assert trailing_failure_rate(t_max, changed, 10, 1, 100) == pytest.approx(1 / 3)


def test_trailing_rate_uses_the_latest_finished_parts():
    t_max = np.array([5.0, 1.0, 4.0, 2.0])
    y = np.array([1, 0, 1, 0])
    assert trailing_failure_rate(t_max, y, now=10, delay=0, window=2) == 1.0


def test_trailing_rate_without_labels_is_nan():
    assert np.isnan(trailing_failure_rate(np.array([5.0]), np.array([1]), 5, 1, 10))


def test_match_mean_hits_the_rate_and_keeps_the_order():
    p = np.random.default_rng(0).beta(0.5, 60, 5000)
    q = match_mean(p, 0.003)
    assert q.mean() == pytest.approx(0.003, rel=1e-6)
    assert (np.diff(q[np.argsort(p)]) >= 0).all()
    np.testing.assert_allclose(match_mean(p, p.mean()), np.clip(p, 1e-9, None), rtol=1e-5)


def test_flag_top_flags_the_highest_scores():
    p = np.array([0.1, 0.9, 0.5, 0.2])
    assert flag_top(p, 0.5).tolist() == [False, True, True, False]


def test_time_batches_keep_equal_start_times_together():
    t = np.repeat(np.arange(50), 20)
    b = time_batches(t, 10)
    assert set(b) == set(range(10))
    assert all(len(set(b[t == v])) == 1 for v in range(50))
    assert (np.diff(b) >= 0).all()

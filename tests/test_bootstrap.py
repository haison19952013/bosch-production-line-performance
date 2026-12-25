import numpy as np
from sklearn.metrics import average_precision_score

from src.research.bootstrap import dispersion, interval, paired_bootstrap, time_block_interval


def _data(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.05).astype(int)
    good = y + rng.normal(0, 1.0, n)
    noise = rng.normal(0, 1.0, n)
    return y, good, noise


def test_same_resample_for_every_model():
    y, good, _ = _data()
    out = paired_bootstrap(
        y, {"a": good, "b": good.copy()}, {"ap": average_precision_score}, n_boot=20
    )
    assert np.array_equal(out[("a", "ap")], out[("b", "ap")])


def test_good_model_beats_noise_with_interval_above_zero():
    y, good, noise = _data()
    out = paired_bootstrap(
        y, {"good": good, "noise": noise}, {"ap": average_precision_score}, n_boot=100
    )
    diff = out[("good", "ap")] - out[("noise", "ap")]
    assert interval(diff)[0] > 0


def test_same_seed_is_reproducible():
    y, good, _ = _data()
    a = paired_bootstrap(y, {"g": good}, {"ap": average_precision_score}, n_boot=10, seed=3)
    b = paired_bootstrap(y, {"g": good}, {"ap": average_precision_score}, n_boot=10, seed=3)
    assert np.array_equal(a[("g", "ap")], b[("g", "ap")])


def test_dispersion_separates_bursts_from_random_failures():
    rng = np.random.default_rng(0)
    t = np.arange(20_000)
    random = (rng.random(20_000) < 0.01).astype(int)
    burst = np.zeros(20_000, dtype=int)
    burst[4_000:4_200] = 1
    value, (low, high) = dispersion(random, t, 500)
    assert low <= value <= high
    value, (_, high) = dispersion(burst, t, 500)
    assert value > 10 * high
    order = rng.permutation(20_000)  # the input order must not matter
    assert dispersion(burst[order], t[order], 500)[0] == value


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

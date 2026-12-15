import numpy as np
from sklearn.metrics import average_precision_score

from src.bootstrap import interval, paired_bootstrap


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

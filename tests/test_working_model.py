import numpy as np
import pandas as pd
import pytest

from src.model import working_model as wm
from src.model.working_model import undersample


@pytest.fixture(scope="module")
def pool():
    """What ``fit`` receives: every failure and ``POOL_PCT`` % of the passes; and all parts."""
    rng = np.random.default_rng(0)
    n = 60_000
    x = pd.DataFrame(rng.normal(size=(n, 3)).astype("float32"), columns=list("abc"))
    x["cat"] = pd.Categorical(rng.choice(["u", "v"], n))
    y = (rng.random(n) < 0.006 * np.exp(x.a - 0.5)).astype(int).to_numpy()
    keep = (y == 1) | (rng.random(n) < wm.POOL_PCT / 100)
    return x[keep].reset_index(drop=True), y[keep], x, y


def test_mean_prediction_matches_the_failure_rate_before_sampling(pool):
    x, y, x_all, y_all = pool
    model = wm.fit(x, y, seeds=(0,))
    assert model.predict(x_all).mean() == pytest.approx(y_all.mean(), rel=0.15)


def test_each_seed_uses_other_passes_and_the_share_is_of_all_passes(pool):
    x, y, _, y_all = pool
    model = wm.fit(x, y, seeds=(0, 1))
    wanted = y.sum() / wm.FAILURES_PER_PASS / (y_all == 0).sum()
    assert model.pass_share == pytest.approx(wanted, rel=0.03)
    a, b = (m.predict_proba(x)[:, 1] for m in model.models)
    assert not np.allclose(a, b)


def test_too_few_passes_uses_all_of_them(pool):
    x, y, *_ = pool
    rows = np.concatenate([np.flatnonzero(y == 1), np.flatnonzero(y == 0)[:500]])
    model = wm.fit(x.iloc[rows].reset_index(drop=True), y[rows], seeds=(0,))
    assert model.pass_share == pytest.approx(wm.POOL_PCT / 100)


def frame() -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(500, 2)).astype("float32"), columns=["a", "b"])
    x.loc[:99, "b"] = np.nan
    x["empty"] = np.float32(np.nan)
    x["cat"] = pd.Categorical(rng.choice(["x", "y"], 500), categories=["y", "x"])
    x.loc[:9, "cat"] = np.nan
    return x, (np.arange(500) % 10 == 0).astype(int)


def test_undersample_keeps_every_failure_and_the_missing_cells():
    x, y = frame()
    xs, ys = undersample(x, y, 100, seed=0)
    assert ys.sum() == 50 and (ys == 0).sum() == 100
    assert xs.b.isna().any() and xs["cat"].cat.categories.tolist() == ["y", "x"]

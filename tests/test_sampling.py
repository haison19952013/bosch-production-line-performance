import numpy as np
import pandas as pd

from src.sampling import fill_missing, smote_missing, smotenc, undersample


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


def test_fill_missing_uses_the_first_frame_only():
    x, _ = frame()
    other = x.copy()
    other["b"] = other.b + 100
    a, b = fill_missing(x, other)
    assert not a.isna().any().any() and not b.isna().any().any()
    assert b.b[0] == a.b[0] == np.float32(x.b.median())
    assert (a["empty"] == 0).all() and a["cat"][0] == "missing"


def test_smotenc_balances_and_keeps_the_real_rows():
    x, y = frame()
    x = fill_missing(x)[0]
    xs, ys = smotenc(x, y, seed=0)
    assert ys.mean() == 0.5
    pd.testing.assert_frame_equal(xs.iloc[:500], x, check_dtype=False)


def test_smote_keeps_routes_ranges_and_categories():
    rng = np.random.default_rng(0)
    f = pd.DataFrame(rng.normal(size=(60, 3)).astype("float32"), columns=["a", "b", "c"])
    f.loc[:29, "b"] = np.nan  # two routes: the first skips b, the second skips c
    f.loc[30:, "c"] = np.nan
    f["empty"] = np.float32(np.nan)
    f["cat"] = pd.Categorical(["x"] * 30 + ["y"] * 30, categories=["x", "y"])
    s = smote_missing(f, 500, seed=1)
    assert list(s.columns) == list(f.columns) and len(s) == 500
    assert s["empty"].isna().all()
    assert (s.b.isna() == (s.cat == "x")).all() and (s.c.isna() == (s.cat == "y")).all()
    assert s.a.between(f.a.min(), f.a.max()).all()
    assert not s.a.isin(f.a).all()  # new values, not copies
    assert s.cat.cat.categories.tolist() == ["x", "y"]

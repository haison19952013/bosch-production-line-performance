import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from sklearn.metrics import average_precision_score

from src.importance import (
    FLAG_GROUP,
    TOTAL_GROUP,
    TreeEvaluator,
    average_precision,
    column_group,
    mean_overlap,
    permutation_drop,
    survivors,
    top,
)


def test_column_group():
    assert column_group("route_flag") == (FLAG_GROUP, "flag")
    assert column_group("cnt_total") == (TOTAL_GROUP, "count")
    assert column_group("cnt_L3_S32") == ("L3_S32", "count")
    assert column_group("cat_L3_S32_F3854") == ("L3_S32", "categorical")
    assert column_group("L0_S1_F28") == ("L0_S1", "raw")


@pytest.fixture(scope="module")
def fitted():
    """Two numeric columns, one categorical, one noise column no label depends on; with gaps."""
    rng = np.random.default_rng(0)
    n = 4000
    x = rng.normal(size=(n, 4)).astype("float32")
    x[:, 2] = rng.integers(0, 5, n)
    logit = 2 * x[:, 0] + 1.5 * np.isin(x[:, 2], [1, 3]) - 2
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    x[rng.random((n, 4)) < 0.2] = np.nan
    x[:, 3] = 1.0  # constant, so no tree can use it
    dm = xgb.DMatrix(x, y, feature_types=["q", "q", "c", "q"], enable_categorical=True)
    params = {"max_depth": 3, "objective": "binary:logistic", "seed": 0, "nthread": 2}
    bst = xgb.train(params, dm, 30)
    return bst, x, y, bst.predict(dm, output_margin=True)


def predict(bst, x):
    dm = xgb.DMatrix(x, feature_types=["q", "q", "c", "q"], enable_categorical=True)
    return bst.predict(dm, output_margin=True)


def test_evaluator_reproduces_xgboost(fitted):
    bst, x, _, margin = fitted
    ev = TreeEvaluator(bst, x)
    assert any(t["cats"] for t in ev.trees)  # the categorical path is exercised
    rows = np.arange(len(x))
    total = sum(ev.tree_margin(i, rows, {}).astype("float64") for i in range(len(ev.trees)))
    assert np.ptp(margin - total) < 1e-4  # equal up to the constant base score


def test_margin_change_equals_full_rescoring(fitted):
    bst, x, _, margin = fitted
    order = np.random.default_rng(1).permutation(len(x))
    shuffled = x.copy()
    shuffled[:, [0, 2]] = x[order][:, [0, 2]]
    delta = TreeEvaluator(bst, x).margin_change({0: x[order, 0], 2: x[order, 2]})
    np.testing.assert_allclose(margin + delta, predict(bst, shuffled), atol=1e-4)


def test_average_precision_equals_sklearn_with_ties():
    rng = np.random.default_rng(2)
    y = (rng.random(3000) < 0.05).astype(int)
    for score in (rng.random(3000), rng.integers(0, 12, 3000) / 12, np.zeros(3000)):
        assert average_precision(y, score) == pytest.approx(average_precision_score(y, score))


def test_permutation_drop_ranks_signal_above_unused(fitted):
    bst, x, y, margin = fitted
    groups = {"signal": [0], "both": [0, 2], "constant": [3]}
    drops = permutation_drop([TreeEvaluator(bst, x)], [margin], y, groups)
    assert (drops.loc["constant"] == 0).all()
    assert drops.loc["both", "drop"] > drops.loc["signal", "drop"] > 0.1


def test_permutation_drop_equals_full_rescoring(fitted):
    bst, x, y, margin = fitted
    order = np.random.default_rng((0, 0)).permutation(len(x))
    shuffled = x.copy()
    shuffled[:, 0] = x[order, 0]
    expected = average_precision_score(y, margin) - average_precision_score(
        y, predict(bst, shuffled)
    )
    drops = permutation_drop([TreeEvaluator(bst, x)], [margin], y, {"signal": [0]}, repeats=1)
    assert drops.loc["signal", "drop"] == pytest.approx(expected, abs=1e-4)
    assert drops.loc["signal", "model_0"] == pytest.approx(expected, abs=1e-4)


def test_top_survivors_and_overlap():
    a = top(pd.Series({"x": 3.0, "z": 2.0, "y": 2.0, "unused": 0.0}), 5)
    assert a == ["x", "y", "z"]
    tops = [a, ["y", "x", "q"], ["x", "q", "y"]]
    assert survivors(tops) == ["x", "y"]
    assert mean_overlap(tops) == pytest.approx((2 + 2 + 3) / 3)

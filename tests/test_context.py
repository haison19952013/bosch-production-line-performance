import numpy as np
import pandas as pd
import pytest

from src.model.calibration import odds_correction
from src.model.working_model import fit
from src.research.context import draw_context, filled_columns, rank_columns


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(6_000, 4)), columns=["weak", "strong", "noise", "same"])
    x["same"] = 1.0
    y = (rng.random(6_000) < 0.02 + 0.3 * (x.strong > 1) + 0.05 * (x.weak > 1)).astype(int)
    return x, y.to_numpy()


def test_a_context_holds_all_failures_and_is_repeatable(data):
    _, y = data
    rows, share = draw_context(y, 2_000, seed=3)
    assert len(rows) == len(set(rows)) == 2_000
    assert y[rows].sum() == y.sum()
    assert share == pytest.approx((2_000 - y.sum()) / (y == 0).sum())
    np.testing.assert_array_equal(rows, draw_context(y, 2_000, seed=3)[0])
    assert set(rows) != set(draw_context(y, 2_000, seed=4)[0])
    with pytest.raises(ValueError, match="cannot draw"):
        draw_context(y, 100_000, seed=0)


def test_the_pass_share_corrects_the_failure_rate_of_a_context(data):
    _, y = data
    rows, share = draw_context(y, 2_000, seed=0)
    rate = np.array([y[rows].mean()])
    assert odds_correction(rate, share, 1.0)[0] == pytest.approx(y.mean())


def test_ranking_finds_the_useful_columns_first(data):
    x, y = data
    order = rank_columns(fit(x, y, seeds=(0, 1)), 10)
    assert order[0] == "strong" and "same" not in order
    assert rank_columns(fit(x, y, seeds=(0,)), 1) == ["strong"]


def test_empty_and_constant_columns_are_left_out():
    y = np.array([1] * 10 + [0] * 1_000)
    x = pd.DataFrame({"full": np.arange(1_010.0), "constant": 1.0})
    x["only failures"] = np.where(y == 1, x.full, np.nan)
    x["enough"] = np.where(np.arange(1_010) < 30, x.full, np.nan)
    assert filled_columns(x, y) == ["full", "enough"]

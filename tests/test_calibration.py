import numpy as np
import pytest

from src.model.calibration import (
    logit,
    odds_correction,
    raw_score_cut,
    reliability_table,
    theory_threshold,
)


def test_logit_is_finite_and_antisymmetric():
    p = np.array([0.0, 0.1, 0.5, 0.9, 1.0])
    out = logit(p)
    assert np.isfinite(out).all()
    assert out[2] == 0.0
    assert out[1] == pytest.approx(-out[3])


def test_odds_correction_undoes_downsampling_and_weight():
    q = np.array([0.001, 0.004, 0.05, 0.3])  # true failure probabilities
    share, w = 0.1, 13.5
    inflated_odds = q / (1 - q) * w / share  # what the downsampled, weighted model outputs
    p = inflated_odds / (1 + inflated_odds)
    assert odds_correction(p, share, w) == pytest.approx(q)
    assert odds_correction(p, 1.0, 1.0) == pytest.approx(p)  # nothing to undo


def test_theory_threshold_and_raw_cut_are_consistent():
    p_star = theory_threshold(10, 500)
    assert p_star == pytest.approx(10 / 510)
    cut = raw_score_cut(p_star, 0.1, 13.5)
    assert cut > p_star  # raw scores are inflated, so the raw cut is higher
    assert odds_correction(np.array([cut]), 0.1, 13.5)[0] == pytest.approx(p_star)


def test_reliability_table_bins():
    rng = np.random.default_rng(0)
    raw = rng.random(2000)
    y = (raw >= np.quantile(raw, 0.995)).astype(int)  # only the top bin fails
    t = reliability_table(y, raw, raw)
    assert list(t.columns) == ["pred", "obs", "n"]
    assert len(t) == 8 and t.n.sum() == 2000
    assert abs(t.n.iloc[0] - 1000) <= 1 and abs(t.n.iloc[-1] - 10) <= 1
    assert t.obs.iloc[-1] == 1.0 and (t.obs.iloc[:-1] == 0).all()
    assert (np.diff(t.pred) > 0).all()  # pred rises with the score rank

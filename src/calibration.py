"""Probability correction for downsampled, weighted training, reliability bins, cost threshold.

A model trained on all failures plus a share ``s`` of passes, with failures weighted by
``w`` (``scale_pos_weight``), outputs odds inflated by ``w / s``. The correction multiplies
the odds back by ``s / w``; no fitting is needed.
"""

import numpy as np
import pandas as pd

RELIABILITY_EDGES = (0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 1.0)  # finer at the top


def logit(p: np.ndarray) -> np.ndarray:
    """Log-odds, with p clipped to [1e-9, 1 - 1e-9] so 0 and 1 stay finite."""
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def odds_correction(p: np.ndarray, pass_share: float, scale_pos_weight: float) -> np.ndarray:
    """Corrected probability: odds_true = odds_model * pass_share / scale_pos_weight."""
    odds = p / (1 - p) * pass_share / scale_pos_weight
    return odds / (1 + odds)


def theory_threshold(cost_fp: float, cost_fn: float) -> float:
    """Calibrated probability above which flagging lowers expected cost: fp / (fp + fn)."""
    return cost_fp / (cost_fp + cost_fn)


def raw_score_cut(p_star: float, pass_share: float, scale_pos_weight: float) -> float:
    """Raw model score whose ``odds_correction`` equals ``p_star`` (the inverse correction)."""
    odds_star = p_star / (1 - p_star) * scale_pos_weight / pass_share
    return odds_star / (1 + odds_star)


def reliability_table(
    y: np.ndarray, raw: np.ndarray, prob: np.ndarray, edges: tuple = RELIABILITY_EDGES
) -> pd.DataFrame:
    """Per score-rank bin of ``raw``: mean predicted ``prob`` (pred), failure rate (obs), parts (n).

    Bins are quantiles of ``raw`` at ``edges``; empty bins are left out.
    """
    cuts = np.quantile(raw, edges)
    b = np.clip(np.searchsorted(cuts, raw, side="right") - 1, 0, len(edges) - 2)
    rows = [
        {"pred": prob[b == i].mean(), "obs": y[b == i].mean(), "n": int((b == i).sum())}
        for i in range(len(edges) - 1)
        if (b == i).any()
    ]
    return pd.DataFrame(rows)

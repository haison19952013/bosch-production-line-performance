"""Helpers for the error analysis: repeat records and clustering of failures in time.

``copy_flags`` uses the ``Id`` gap (leakage risk 11), so it describes errors only and must never
become a feature of the working model.
"""

import numpy as np
import pandas as pd

from src.neighbours import neighbour_features

MAX_ID_GAP = 3  # same definition of a close pair as docs/results/neighbour_copies.md


def copy_flags(pop: pd.DataFrame) -> pd.DataFrame:
    """``is_repeat`` (an earlier record of the part exists) and ``has_repeat`` (a later one does).

    ``pop`` needs ``Id``, ``t_min`` and ``t_max``; index and row order are kept. Two records are a
    pair if they are next to each other in ``(t_min, Id)`` order, share ``t_min`` and their ``Id``
    differs by at most ``MAX_ID_GAP``.
    """
    f = neighbour_features(pop)
    return pd.DataFrame(
        {
            "is_repeat": (f.gap_prev <= MAX_ID_GAP) & (f.rank_in_group > 0),
            "has_repeat": (f.gap_next <= MAX_ID_GAP) & (f.dt_next == 0),
        }
    )


def dispersion(y: np.ndarray, t: np.ndarray, window: int, n_shuffles: int = 200, seed: int = 0):
    """How strongly failures cluster in time, and the 95% range without clustering.

    Rows are ordered by ``t`` and cut into windows of ``window`` rows; the value is the variance of
    the failures per window divided by their mean (about 1 if failures are spread at random). The
    range comes from shuffling the labels.
    """
    y = np.asarray(y)[np.argsort(t, kind="stable")]
    n = len(y) // window * window

    def ratio(v: np.ndarray) -> float:
        counts = v[:n].reshape(-1, window).sum(axis=1)
        return float(counts.var(ddof=1) / counts.mean())

    rng = np.random.default_rng(seed)
    null = [ratio(rng.permutation(y)) for _ in range(n_shuffles)]
    return ratio(y), (float(np.quantile(null, 0.025)), float(np.quantile(null, 0.975)))

"""Turning scores into alerts when the failure rate drifts: label delay, prior shift, alert budget.

Everything here uses only what is known when a batch is scored. A part's label exists once its last
timestamp is ``delay`` in the past, the same rule as the purge in ``src.splits.rolling_folds``.
"""

import numpy as np
import pandas as pd

from src.config import RECENT_PARTS
from src.model.calibration import logit

MIN_SHIFT_PARTS = 10_000  # the rule was tested on batches of about 14,200 parts


def trailing_failure_rate(
    t_max: np.ndarray, y: np.ndarray, now: float, delay: float, window: int
) -> float:
    """Failure rate of the ``window`` most recently finished parts whose label is known at ``now``.

    A label is known when ``t_max < now - delay``. NaN when no label is known yet.
    """
    known = np.flatnonzero(np.asarray(t_max) < now - delay)
    if len(known) == 0:
        return float("nan")
    order = np.argsort(np.asarray(t_max)[known], kind="stable")
    return float(np.asarray(y)[known[order[-window:]]].mean())


def recent_failure_rate(results: pd.DataFrame, window: int = RECENT_PARTS) -> float:
    """Failure rate of the ``window`` most recently finished parts of a file of known results."""
    newest = results.sort_values("t_max", kind="stable").tail(window)
    return float(newest.Response.mean())


def match_mean(p: np.ndarray, rate: float) -> np.ndarray:
    """Shift all log-odds by one constant so that the mean probability equals ``rate``."""
    if not 0 < rate < 1:
        raise ValueError("rate must be between 0 and 1")
    z = logit(np.asarray(p, dtype="float64"))
    lo, hi = -40.0, 40.0
    for _ in range(80):  # the mean grows with the shift, so bisection finds it
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (1 / (1 + np.exp(-(z + mid)))).mean() < rate else (lo, mid)
    return 1 / (1 + np.exp(-(z + (lo + hi) / 2)))


def follow_recent_rate(
    p: np.ndarray,
    now: float,
    t_max: np.ndarray,
    y: np.ndarray,
    delay: float,
    window: int = RECENT_PARTS,
) -> tuple[np.ndarray, float]:
    """Scores ``p`` of one batch shifted to the failure rate known at ``now``, and that rate.

    ``t_max`` and ``y`` are the finished parts to look back on. Alerting on the result at 10/510 is
    the alert rule of the XGBoost model since week 8.1 (docs/results/operating_point.md).
    """
    rate = trailing_failure_rate(t_max, y, now, delay, window)
    return match_mean(p, rate), rate


def alerts(
    p: np.ndarray, threshold: float, recent_rate: float | None = None
) -> tuple[np.ndarray, np.ndarray, str]:
    """The alert rule of the model for one batch: probabilities to alert on, alerts, and the rule in
    words.

    With ``recent_rate`` the batch is shifted so that its mean equals that rate. This needs a large
    batch: the shift would give a single part the average probability, whatever its score.
    """
    rule = f"probability >= {threshold:.2%}"
    if recent_rate is None:
        return p, p >= threshold, f"{rule}, not shifted: no recent failure rate given"
    if len(p) < MIN_SHIFT_PARTS:
        why = f"{len(p):,} parts are fewer than {MIN_SHIFT_PARTS:,}"
        return p, p >= threshold, f"{rule}, not shifted: {why}"
    shifted = match_mean(p, recent_rate)
    return shifted, shifted >= threshold, f"{rule}, shifted to a failure rate of {recent_rate:.3%}"


def flag_top(p: np.ndarray, share: float) -> np.ndarray:
    """True for the ``share`` of parts with the highest scores (ties by position)."""
    p = np.asarray(p, dtype="float64")
    flag = np.zeros(len(p), dtype=bool)
    flag[np.argsort(-p, kind="stable")[: int(np.ceil(share * len(p)))]] = True
    return flag


def time_batches(t_min: np.ndarray, n: int) -> np.ndarray:
    """Batch number 0 to n - 1 by start time, about equal in size; ties stay together."""
    t_min = np.asarray(t_min, dtype="float64")
    edges = np.quantile(t_min, np.linspace(0, 1, n + 1)[1:-1])
    return np.searchsorted(edges, t_min, side="left")

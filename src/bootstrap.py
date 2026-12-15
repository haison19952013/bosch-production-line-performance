"""Paired bootstrap for comparing models on the same holdout.

Parts are resampled with replacement, and every model is scored on the SAME resample, so
differences between models are paired. With about 1,000 failures the sampling noise is large,
so a difference whose interval contains 0 should not be read as a win.
"""

from collections.abc import Callable

import numpy as np


def paired_bootstrap(
    y,
    scores: dict[str, np.ndarray],
    metrics: dict[str, Callable],
    n_boot: int = 500,
    seed: int = 0,
) -> dict[tuple[str, str], np.ndarray]:
    """Metric values on ``n_boot`` resamples, keyed by (model, metric).

    ``metrics`` maps a name to ``f(y, score) -> float``. Resamples with no failure are
    redrawn, since the metrics are undefined there.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    out = {(m, k): np.empty(n_boot) for m in scores for k in metrics}
    for b in range(n_boot):
        while True:
            idx = rng.integers(0, len(y), len(y))
            if y[idx].any():
                break
        for m, s in scores.items():
            for k, f in metrics.items():
                out[(m, k)][b] = f(y[idx], s[idx])
    return out


def interval(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of bootstrap values."""
    lo, hi = np.percentile(values, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)

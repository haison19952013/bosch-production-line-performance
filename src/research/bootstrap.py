"""Uncertainty of a result: bootstrap intervals, and a test for failures that come in bursts.

``paired_bootstrap`` resamples parts with replacement and scores every model on the SAME resample,
so differences between models are paired. With about 1,000 failures the sampling noise is large,
so a difference whose interval contains 0 should not be read as a win. ``time_block_interval``
resamples whole periods, which is wider and more honest when failures cluster in time.
"""

from collections.abc import Callable

import numpy as np
from sklearn.metrics import average_precision_score

from src.metrics import average_precision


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


BOOT_CHUNKS, BOOT_PER_CHUNK = 8, 25


def _boot(args) -> dict:
    y, scores, seed = args
    return paired_bootstrap(y, scores, {"ap": average_precision_score}, BOOT_PER_CHUNK, seed)


def boot_ap(pool, y: np.ndarray, scores: dict) -> dict:
    """PR-AUC of every model on 200 shared resamples (8 chunks in parallel)."""
    parts = list(pool.map(_boot, [(y, scores, s) for s in range(BOOT_CHUNKS)]))
    return {m: np.concatenate([p[(m, "ap")] for p in parts]) for m in scores}


def time_block_interval(
    y: np.ndarray, a: np.ndarray, b: np.ndarray, t: np.ndarray, n_blocks: int = 20, reps: int = 300
) -> tuple[float, float]:
    """95% interval of PR-AUC(a) - PR-AUC(b) when whole periods of ``t`` are resampled.

    Failures come in bursts, so parts of one period are not independent and the interval that
    resamples single parts is too narrow. Parts with the same ``t`` stay together.
    """
    edges = np.quantile(t, np.linspace(0, 1, n_blocks + 1)[1:-1])
    block = np.searchsorted(edges, t, side="right")
    rows = [np.flatnonzero(block == i) for i in range(n_blocks)]
    rng = np.random.default_rng(0)
    diff = np.empty(reps)
    for r in range(reps):
        i = np.concatenate([rows[j] for j in rng.integers(0, n_blocks, n_blocks)])
        diff[r] = average_precision(y[i], a[i]) - average_precision(y[i], b[i])
    low, high = np.quantile(diff, [0.025, 0.975])
    return float(low), float(high)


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

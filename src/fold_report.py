"""Shared reporting for the rolling-fold experiments: the per-block row and a parallel bootstrap."""

import numpy as np
from sklearn.metrics import average_precision_score

from src.bootstrap import paired_bootstrap
from src.calibration import theory_threshold
from src.config import COST_FN, COST_FP
from src.importance import average_precision
from src.metrics import cost_at, recall_at_rate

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


def summary(y: np.ndarray, blocks: list[np.ndarray], s: np.ndarray) -> dict:
    """One report row: PR-AUC per block and pooled, recall at 1% and 3% alerts, cost, mean score."""
    ends = np.cumsum([len(b) for b in blocks])[:-1]
    per = [average_precision_score(b, p) for b, p in zip(blocks, np.split(s, ends), strict=True)]
    nothing = COST_FN * y.sum()
    cost = cost_at(y, s, theory_threshold(COST_FP, COST_FN), COST_FP, COST_FN) / nothing
    return {
        **{f"block {i + 1}": f"{v:.4f}" for i, v in enumerate(per)},
        "pooled PR-AUC": f"{average_precision_score(y, s):.4f}",
        "recall@1%": f"{recall_at_rate(y, s, 0.01):.3f}",
        "recall@3%": f"{recall_at_rate(y, s, 0.03):.3f}",
        "cost vs nothing": f"{cost:.1%}",
        "mean predicted": f"{s.mean():.3%}",
    }

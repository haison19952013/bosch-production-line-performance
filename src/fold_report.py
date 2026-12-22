"""Shared reporting for the rolling-fold experiments: the per-block row and a parallel bootstrap."""

import numpy as np
from sklearn.metrics import average_precision_score

from src.bootstrap import paired_bootstrap
from src.calibration import theory_threshold
from src.metrics import cost_at, recall_at_rate

COST_FP, COST_FN = 10, 500
BOOT_CHUNKS, BOOT_PER_CHUNK = 8, 25


def _boot(args) -> dict:
    y, scores, seed = args
    return paired_bootstrap(y, scores, {"ap": average_precision_score}, BOOT_PER_CHUNK, seed)


def boot_ap(pool, y: np.ndarray, scores: dict) -> dict:
    """PR-AUC of every model on 200 shared resamples (8 chunks in parallel)."""
    parts = list(pool.map(_boot, [(y, scores, s) for s in range(BOOT_CHUNKS)]))
    return {m: np.concatenate([p[(m, "ap")] for p in parts]) for m in scores}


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

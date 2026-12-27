"""Compare models on the same evaluation parts of the rolling folds: one table, paired differences.

Used by the comparisons with NVIDIA Kumo Tabular (week 7.4). ``Comparison`` computes everything
once; ``table`` and ``gap`` only format it.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import recall_at_rate
from src.model.calibration import odds_correction
from src.research.bootstrap import boot_ap, interval, time_block_interval
from src.research.fold_models import fold_metrics

JOBS = 8


class Comparison:
    """Scores of several models for the same parts.

    ``df`` has ``Id``, ``fold``, ``Response`` and one column per model, ``names`` maps the name in
    the report to that column, and ``t`` is the start time of each part.
    """

    def __init__(self, df: pd.DataFrame, names: dict[str, str], t: np.ndarray):
        self.y, self.t = df.Response.to_numpy(), np.asarray(t)
        self.scores = {n: df[c].to_numpy() for n, c in names.items()}
        key = df[["Id", "fold", "Response"]]
        self.metrics = {n: fold_metrics(key.assign(p=p)) for n, p in self.scores.items()}
        self.recall3 = {n: recall_at_rate(self.y, p, 0.03) for n, p in self.scores.items()}
        with ProcessPoolExecutor(JOBS) as pool:
            self.boot = boot_ap(pool, self.y, self.scores)

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "model": n,
                **{f"block {i + 1}": f"{v:.4f}" for i, v in enumerate(m["pr_auc_fold"])},
                "pooled PR-AUC": f"{m['pr_auc']:.4f}",
                "recall@1%": f"{m['recall_top_1pct']:.3f}",
                "recall@3%": f"{self.recall3[n]:.3f}",
                "MCC": f"{m['mcc']:.3f}",
                "cost vs nothing": f"{m['cost_vs_nothing']:.1%}",
            }
            for n, m in self.metrics.items()
        )

    def parts_interval(self, a: str, b: str) -> tuple[float, float]:
        return interval(self.boot[a] - self.boot[b])

    def periods_interval(self, a: str, b: str) -> tuple[float, float]:
        return time_block_interval(self.y, self.scores[a], self.scores[b], self.t)

    def not_worse(self, a: str, b: str) -> int:
        """In how many blocks the PR-AUC of ``a`` is at least that of ``b``."""
        folds = (self.metrics[m]["pr_auc_fold"] for m in (a, b))
        return sum(x >= z for x, z in zip(*folds, strict=True))

    def gap(self, a: str, b: str) -> dict:
        low, high = self.parts_interval(a, b)
        t_low, t_high = self.periods_interval(a, b)
        return {
            "comparison": f"{a} minus {b}",
            "PR-AUC": f"{self.metrics[a]['pr_auc'] - self.metrics[b]['pr_auc']:+.4f}",
            "95% interval, parts": f"{low:+.4f} to {high:+.4f}",
            "95% interval, 20 periods": f"{t_low:+.4f} to {t_high:+.4f}",
            "blocks not worse": f"{self.not_worse(a, b)} of 4",
            "recall@3%": f"{self.recall3[a] - self.recall3[b]:+.3f}",
        }


def load_draws(
    data: Path, size: str, n_draws: int
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """What ``kumo_score.py run`` saved below ``data``: scores per part, costs, single draws.

    The probabilities of the draws are averaged (column ``kumo``) and then corrected once for the
    extra failures in the context, as the XGBoost model does over its seeds. The single draws are
    corrected too.
    """
    parts, costs, single = [], [], []
    for k in range(1, 5):
        folder = data / f"fold_{k}"
        share = json.loads((folder / "info.json").read_text(encoding="utf-8"))["pass_share"]
        draws = [np.load(folder / f"kumo_{size}_draw_{d}.npz") for d in range(n_draws)]
        raw = np.stack([d["p"] for d in draws]).astype("float64")
        s = pd.read_parquet(folder / "scores.parquet").assign(fold=k)
        s["kumo"] = odds_correction(raw.mean(axis=0), share, 1.0)
        parts.append(s)
        single.append(odds_correction(raw, share, 1.0))
        names = ("fit_seconds", "seconds_per_1000", "peak_gib")
        costs += [{"fold": k, "parts": len(s), **{n: float(d[n]) for n in names}} for d in draws]
    return pd.concat(parts, ignore_index=True), pd.DataFrame(costs), np.concatenate(single, axis=1)


def same_parts(a: pd.DataFrame, b: pd.DataFrame) -> None:
    """Stop unless both tables hold the same parts, in the same order, with the same labels."""
    if not np.array_equal(a.Id, b.Id) or not np.array_equal(a.Response, b.Response):
        raise ValueError("the two tables of scores belong to other parts")

"""Tables for the markdown reports in docs/results/.

``summary`` gives one row for the rolling folds. ``holdout_table`` is the older valid and test
table: thresholds are chosen on valid only and applied unchanged to test.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef

from src.config import COST_FN, COST_FP
from src.metrics import best_cost_threshold, best_mcc_threshold, cost_at, recall_at_rate
from src.model.calibration import theory_threshold


def md_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub markdown table (no extra dependency)."""
    rows = [list(df.columns), ["---"] * len(df.columns)]
    rows += [[str(v) for v in r] for r in df.itertuples(index=False)]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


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


def holdout_table(scores: dict[str, pd.Series], ho: pd.DataFrame) -> pd.DataFrame:
    """One row per model. ``ho`` has columns ``Response`` and ``split`` (valid or test)."""
    v, t = (ho.split == "valid").to_numpy(), (ho.split == "test").to_numpy()
    yv, yt = ho.Response.to_numpy()[v], ho.Response.to_numpy()[t]
    cost_none = int(yt.sum()) * COST_FN
    rows = []
    for name, s in scores.items():
        sv, st = s.to_numpy()[v], s.to_numpy()[t]
        thr, _ = best_mcc_threshold(yv, sv)
        thr_c, _ = best_cost_threshold(yv, sv, COST_FP, COST_FN)
        rows.append(
            {
                "model": name,
                "PR-AUC valid": f"{average_precision_score(yv, sv):.4f}",
                "PR-AUC test": f"{average_precision_score(yt, st):.4f}",
                "MCC test": f"{matthews_corrcoef(yt, st >= thr):.3f}",
                "recall@1% test": f"{recall_at_rate(yt, st, 0.01):.3f}",
                "cost vs nothing": f"{cost_at(yt, st, thr_c, COST_FP, COST_FN) / cost_none:.1%}",
            }
        )
    return pd.DataFrame(rows)

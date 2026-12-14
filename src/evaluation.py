"""Compare several score columns on the same valid/test holdout.

Thresholds are chosen on valid only and applied unchanged to test.
"""

import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef

from src.metrics import best_cost_threshold, best_mcc_threshold, cost_at, recall_at_rate

COST_FP, COST_FN = 10, 500  # Scania APS costs; an assumption, Bosch publishes none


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

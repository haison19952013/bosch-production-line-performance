"""Week 7.5: do the XGBoost model and NVIDIA Kumo Tabular catch the same failures?

Uses the saved scores of the rolling folds (kumo_report.py). Each model flags the same share of its
riskiest parts in every block, so both flag equally many; then once more with the alert rule of the
XGBoost model. XGBoost with 100 columns (XGBoost on the 100 columns of Kumo) shows how much two
similar models overlap.

A description for docs/model_comparison.md, made after the go or no-go of week 7.4; nothing is
chosen from it. Test split never read. Writes docs/results/model_overlap.md.

Usage: uv run python scripts/experiments/model_overlap.py   (under a minute)
"""

import numpy as np
import pandas as pd

from src.config import COST_FN, COST_FP
from src.features.tables import counts_with_flag
from src.metrics import average_precision, recall_at_rate
from src.model.calibration import theory_threshold
from src.my_dirs import PARQUET, RESULTS
from src.research.fold_models import alert_scores
from src.research.reporting import md_table

NAMES = {"XGBoost model": "s", "Kumo": "kumo", "XGBoost with 100 columns": "xgb_100"}
RATES = (0.005, 0.01, 0.03)


def riskiest(df: pd.DataFrame, column: str, share: float) -> np.ndarray:
    """True for the riskiest ``share`` of the parts of each block."""
    group = df.groupby("fold")[column]
    rank = group.rank(ascending=False, method="first")
    return (rank <= share * group.transform("size")).to_numpy()


def overlap_row(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    bad = y == 1
    return {
        "flagged by each": f"{a.sum():,}" if a.sum() == b.sum() else f"{a.sum():,}, {b.sum():,}",
        "flagged by both": f"{(a & b).sum():,}",
        "failures: both": f"{(a & b & bad).sum():,}",
        "only first": f"{(a & ~b & bad).sum():,}",
        "only second": f"{(~a & b & bad).sum():,}",
        "neither": f"{(~a & ~b & bad).sum():,}",
        "fail rate, flagged by both": f"{y[a & b].mean():.1%}",
        "only by first": f"{y[a & ~b].mean():.1%}",
        "only by second": f"{y[~a & b].mean():.1%}",
    }


def cost(y: np.ndarray, flagged: np.ndarray) -> int:
    return COST_FP * int((y[flagged] == 0).sum()) + COST_FN * int(y[~flagged].sum())


def mean_log_odds(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = (np.log(p / (1 - p)) for p in (a.astype("float64"), b.astype("float64")))
    return 1 / (1 + np.exp(-(a + b) / 2))


def main() -> None:
    df = pd.read_parquet(PARQUET / "kumo" / "fold_scores.parquet")
    y, fold = df.Response.to_numpy(), df.fold.to_numpy()
    p = {n: df[c].to_numpy() for n, c in NAMES.items()}

    pairs = []
    for second in ("Kumo", "XGBoost with 100 columns"):
        for share in RATES:
            a, b = (riskiest(df, NAMES[n], share) for n in ("XGBoost model", second))
            pairs.append(
                {"pair": f"XGBoost model, {second}", "share": f"{share:.1%}"} | overlap_row(y, a, b)
            )
    cut = theory_threshold(COST_FP, COST_FN)
    key = df[["Id", "fold", "Response"]]
    by_rule = {n: alert_scores(key.assign(p=v)).to_numpy() >= cut for n, v in p.items()}
    pairs.append(
        {"pair": "XGBoost model, Kumo", "share": "alert rule"}
        | overlap_row(y, by_rule["XGBoost model"], by_rule["Kumo"])
    )
    sets = {**by_rule, "XGBoost model and Kumo agree": by_rule["XGBoost model"] & by_rule["Kumo"],
            "XGBoost model or Kumo": by_rule["XGBoost model"] | by_rule["Kumo"]}  # fmt: skip
    rule = [
        {
            "flagged by": n,
            "parts": f"{f.sum():,}",
            "failures found": f"{y[f].sum():,} ({y[f].sum() / y.sum():.1%})",
            "share of the flagged that fail": f"{y[f].mean():.1%}",
            "cost vs nothing": f"{cost(y, f) / (y.sum() * COST_FN):.1%}",
        }
        for n, f in sets.items()
    ]

    counts = counts_with_flag().loc[df.Id]
    a, b, bad = riskiest(df, "s", 0.01), riskiest(df, "kumo", 0.01), y == 1
    groups = {
        "failures caught by both": a & b & bad,
        "failures caught only by the XGBoost model": a & ~b & bad,
        "failures caught only by Kumo": ~a & b & bad,
        "failures missed by both": ~a & ~b & bad,
        "all parts": np.ones(len(y), dtype=bool),
    }
    who = [
        {
            "group": n,
            "parts": f"{m.sum():,}",
            "route flag": f"{counts.route_flag[m].mean():.0%}",
            "visited L1_S24": f"{(counts.cnt_L1_S24[m] > 0).mean():.0%}",
            "visited L3_S38": f"{(counts.cnt_L3_S38[m] > 0).mean():.0%}",
        }
        for n, m in groups.items()
    ]

    mixes = {
        **p,
        "XGBoost model and Kumo, mean log odds": mean_log_odds(p["XGBoost model"], p["Kumo"]),
    }
    mixed = [
        {
            "scores": n,
            **{f"block {k}": f"{average_precision(y[fold == k], v[fold == k]):.4f}"
               for k in range(1, 5)},
            "pooled PR-AUC": f"{average_precision(y, v):.4f}",
            "recall@1%": f"{recall_at_rate(y, v, 0.01):.3f}",
            "recall@3%": f"{recall_at_rate(y, v, 0.03):.3f}",
        }
        for n, v in mixes.items()
    ]  # fmt: skip
    text = [
        "# Do the XGBoost model and Kumo Tabular catch the same failures? (week 7.5)",
        "",
        f"Generated by `scripts/experiments/model_overlap.py`. {len(df):,} parts, {y.sum():,} "
        f"failures ({y.mean():.3%}), four rolling evaluation blocks. Kumo: large, 100 columns, 8 "
        "draws. A description made after the go or no-go; nothing is chosen from it. Test split "
        "not read.",
        "",
        "## Overlap",
        "",
        "Each model flags the same share of its riskiest parts in every block. Last row: the "
        "alert rule of the XGBoost model, where the two models flag different numbers.",
        "",
        md_table(pd.DataFrame(pairs)),
        "",
        "## With the alert rule",
        "",
        md_table(pd.DataFrame(rule)),
        "",
        "## Which failures?",
        "",
        "Riskiest 1% of each block.",
        "",
        md_table(pd.DataFrame(who)),
        "",
        "## Does averaging the two models help?",
        "",
        md_table(pd.DataFrame(mixed)),
    ]
    (RESULTS / "model_overlap.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

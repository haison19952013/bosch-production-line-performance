"""Week 7.4, step 3: does NVIDIA Kumo Tabular beat the working model S?

Compares, on the 567,917 parts of the four rolling evaluation blocks:

- S          the working model, 767 columns (saved scores)
- XGB-100    the same settings on the fold's 100 columns; S to XGB-100 is the effect of the columns
- Kumo-100   Kumo Tabular on the same 100 columns, 8 draws of 60,000 parts; XGB-100 to Kumo-100 is
             the effect of the model
- XGB-100, draw 0   XGBoost on the parts of one Kumo context only

Decision rule, approved by the user on 2026-12-26 before the model had scored any evaluation part:

    GO if, for Kumo-100 minus S: (1) the 95% paired-bootstrap interval of pooled PR-AUC is above 0,
    (2) PR-AUC is not worse in at least 3 of 4 blocks, and (3) pooled recall at 3% alerts does not
    fall. Otherwise NO-GO. The part bootstrap decides; if the interval that resamples 20 periods
    disagrees, the result is called not robust.

GO makes Kumo a candidate, it does not replace S by itself. The other comparisons never change the
decision. One configuration only: size, draws and context were fixed before (see
docs/foundation_model_plan.md); only time or memory may force a smaller one.

Kumo's probabilities are averaged over the draws and then corrected once for the extra failures in
the context, as S does over its seeds. Test split never read. Writes
docs/results/foundation_model.md and data/parquet/kumo/fold_scores.parquet.

Usage: uv run python scripts/experiments/kumo_report.py --size large --draws 8   (about 3 minutes)
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.config import COST_FN, COST_FP
from src.metrics import average_precision, recall_at_rate
from src.model.calibration import odds_correction, theory_threshold
from src.my_dirs import PARQUET, RESULTS
from src.research.bootstrap import boot_ap, interval, time_block_interval
from src.research.fold_models import SCORES, alert_scores, fold_metrics
from src.research.reporting import md_table
from src.splits import load_timeline

KUMO = PARQUET / "kumo"
CUT = theory_threshold(COST_FP, COST_FN)
JOBS = 8


def load(size: str, n_draws: int) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Scores of every model per part, what each draw took, and Kumo's corrected single draws."""
    parts, costs, single = [], [], []
    for k in range(1, 5):
        folder = KUMO / f"fold_{k}"
        share = json.loads((folder / "info.json").read_text(encoding="utf-8"))["pass_share"]
        draws = [np.load(folder / f"kumo_{size}_draw_{d}.npz") for d in range(n_draws)]
        raw = np.stack([d["p"] for d in draws]).astype("float64")
        s = pd.read_parquet(folder / "scores.parquet").assign(fold=k)
        s["kumo"] = odds_correction(raw.mean(axis=0), share, 1.0)
        parts.append(s)
        single.append(odds_correction(raw, share, 1.0))
        names = ("fit_seconds", "seconds_per_1000", "peak_gib")
        costs += [{"fold": k, "parts": len(s), **{n: float(d[n]) for n in names}} for d in draws]
    df = pd.concat(parts, ignore_index=True)
    old = pd.read_parquet(PARQUET / SCORES)
    if not np.array_equal(old.Id, df.Id) or not np.array_equal(old.Response, df.Response):
        raise ValueError("the saved scores of S belong to other parts")
    return df.assign(s=old.p.to_numpy()), pd.DataFrame(costs), np.concatenate(single, axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--size", default="large")
    ap.add_argument("--draws", type=int, default=8)
    args = ap.parse_args()
    df, costs, single = load(args.size, args.draws)
    df.to_parquet(KUMO / "fold_scores.parquet", index=False)
    y = df.Response.to_numpy()
    names = {
        "S": "s",
        "XGB-100": "xgb_100",
        "Kumo-100": "kumo",
        "XGB-100, draw 0": "xgb_100_draw_0",
    }
    scores = {n: df[c].to_numpy() for n, c in names.items()}
    metrics = {
        n: fold_metrics(df[["Id", "fold", "Response"]].assign(p=p)) for n, p in scores.items()
    }
    recall3 = {n: recall_at_rate(y, p, 0.03) for n, p in scores.items()}
    with ProcessPoolExecutor(JOBS) as pool:
        boot = boot_ap(pool, y, scores)
    t = load_timeline().set_index("Id").t_min.loc[df.Id].to_numpy()

    rows = [
        {
            "model": n,
            **{f"block {i + 1}": f"{v:.4f}" for i, v in enumerate(m["pr_auc_fold"])},
            "pooled PR-AUC": f"{m['pr_auc']:.4f}",
            "recall@1%": f"{m['recall_top_1pct']:.3f}",
            "recall@3%": f"{recall3[n]:.3f}",
            "MCC": f"{m['mcc']:.3f}",
            "cost vs nothing": f"{m['cost_vs_nothing']:.1%}",
        }
        for n, m in metrics.items()
    ]

    def gap(a: str, b: str) -> dict:
        low, high = interval(boot[a] - boot[b])
        t_low, t_high = time_block_interval(y, scores[a], scores[b], t)
        pairs = zip(metrics[a]["pr_auc_fold"], metrics[b]["pr_auc_fold"], strict=True)
        return {
            "comparison": f"{a} minus {b}",
            "PR-AUC": f"{metrics[a]['pr_auc'] - metrics[b]['pr_auc']:+.4f}",
            "95% interval, parts": f"{low:+.4f} to {high:+.4f}",
            "95% interval, 20 periods": f"{t_low:+.4f} to {t_high:+.4f}",
            "blocks not worse": f"{sum(x >= z for x, z in pairs)} of 4",
            "recall@3%": f"{recall3[a] - recall3[b]:+.3f}",
        }

    low, _ = interval(boot["Kumo-100"] - boot["S"])
    t_low, _ = time_block_interval(y, scores["Kumo-100"], scores["S"], t)
    kumo, s = metrics["Kumo-100"]["pr_auc_fold"], metrics["S"]["pr_auc_fold"]
    not_worse = sum(a >= b for a, b in zip(kumo, s, strict=True))
    go = low > 0 and not_worse >= 3 and recall3["Kumo-100"] >= recall3["S"]
    robust = (t_low > 0) == (low > 0)
    recall_change = recall3["Kumo-100"] - recall3["S"]
    conditions = [
        {"condition": c, "found": f, "met": "yes" if ok else "**no**"}
        for c, f, ok in (
            ("95% interval of the PR-AUC difference is above 0", f"starts at {low:+.4f}", low > 0),
            ("not worse in at least 3 of 4 blocks", f"{not_worse} of 4", not_worse >= 3),
            ("recall at 3% alerts does not fall", f"{recall_change:+.4f}", recall_change >= 0),
        )
    ]

    calibration = []
    for n in ("S", "Kumo-100"):
        shifted = alert_scores(df[["Id", "fold", "Response"]].assign(p=scores[n])).to_numpy()
        for k in range(1, 5):
            r = (df.fold == k).to_numpy()
            flag = r & (shifted >= CUT)
            calibration.append(
                {
                    "model": n,
                    "block": k,
                    "failure rate": f"{y[r].mean():.3%}",
                    "mean prediction": f"{scores[n][r].mean():.3%}",
                    "flagged": f"{flag.sum():,}",
                    "failure rate of the flagged": f"{y[flag].mean():.1%}",
                    "their mean prediction (before the shift)": f"{scores[n][flag].mean():.1%}",
                }
            )
    each = [f"{average_precision(y, p):.4f}" for p in single]
    seconds = costs.fit_seconds + costs.seconds_per_1000 * costs.parts / 1000
    text = [
        "# NVIDIA Kumo Tabular against the working model S (week 7.4)",
        "",
        "Generated by `scripts/experiments/kumo_report.py`; its docstring holds the decision rule, "
        f"fixed before the run. {len(df):,} parts, {y.sum():,} failures ({y.mean():.3%}). "
        f"Kumo Tabular, size {args.size}, {args.draws} draws of 60,000 labelled parts and 100 "
        "columns per fold. Test split not read.",
        "",
        "## Result",
        "",
        md_table(pd.DataFrame(rows)),
        "",
        md_table(pd.DataFrame([gap("Kumo-100", "S"), gap("Kumo-100", "XGB-100"),
                               gap("XGB-100", "S"), gap("Kumo-100", "XGB-100, draw 0")])),
        "",
        f"**By the rule: {'GO' if go else 'NO-GO'}.** Kumo-100 against S:",
        "",
        md_table(pd.DataFrame(conditions)),
        "",
        "If whole periods are resampled instead of single parts, the interval of the difference is "
        f"{'above' if t_low > 0 else 'not above'} 0"
        f"{'.' if robust else ', so that first condition is not robust.'}",
        "",
        "The columns were ranked by XGBoost, which favours XGBoost.",
        "",
        "## Can its probabilities be trusted?",
        "",
        "The context holds far more failures than the factory, so the odds are corrected by the "
        "share of passes in the context. This is exact only if the model takes over the class mix "
        "of its context. Flagged: by the alert rule of S.",
        "",
        md_table(pd.DataFrame(calibration)),
        "",
        "## One draw or eight?",
        "",
        f"PR-AUC of the single draws: {', '.join(each)}. Averaged: "
        f"{metrics['Kumo-100']['pr_auc']:.4f}.",
        "",
        "## What it costs to run",
        "",
        f"{seconds.sum() / 60:.0f} minutes on an RTX 3060 for all parts and draws: "
        f"{costs.fit_seconds.median():.0f} s to read one context and "
        f"{costs.seconds_per_1000.median():.2f} s per 1,000 parts and draw. Largest use of "
        f"graphics memory {costs.peak_gib.max():.1f} GiB. S scores 1.18 million parts in 20 s "
        "on the processor.",
    ]  # fmt: skip
    (RESULTS / "foundation_model.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("GO" if go else "NO-GO", "robust" if robust else "not robust")


if __name__ == "__main__":
    main()

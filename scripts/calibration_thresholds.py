"""Week 4: calibration, reliability curves, and thresholds chosen on valid, reported on test.

Model: default XGBoost on route flag + 51 route counts + 702 raw columns, trained on the
10% working sample (all failures, 10% of passes) of the TRAIN split with
`scale_pos_weight` = pass:failure ratio of that sample.

Calibration variants (probabilities for each part):
  raw       the model's own score; inflated by the sampling and the weight
  formula   odds_true = odds_model * (pass share kept) / scale_pos_weight; no fitting
  platt     logistic regression on logit(raw), fitted on the EARLIER half of valid
  isotonic  isotonic regression on raw, fitted on the earlier half of valid
Checked on the LATER half of valid and on test (the failure rate drifts: valid 0.31%, test
0.41%). Thresholds use the full valid and ignore the calibration (they are monotone in the
raw score): best MCC, best cost (10 per false alarm, 500 per miss: Scania, an assumption),
and the theory threshold p >= 10 / (10 + 500) on the formula probability. Test is read once
here, to report; nothing is chosen on it.

Writes docs/results/calibration_thresholds.md and docs/results/figures/reliability.png.

Usage: uv run python scripts/calibration_thresholds.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    matthews_corrcoef,
)
from xgboost import XGBClassifier  # noqa: E402

from src.metrics import best_cost_threshold, best_mcc_threshold, cost_at  # noqa: E402
from src.my_dirs import RESULTS  # noqa: E402
from src.reporting import md_table  # noqa: E402
from src.training_data import counts_with_flag, kept_columns, load_features, sample_where  # noqa: E402

SEED = 0
PASS_PCT = 10
COST_FP, COST_FN = 10, 500
EDGES = (0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 1.0)  # score-rank bins, fine at the top
COLORS = {"raw": "#257de0", "formula": "#f47230", "platt": "#00b894"}  # validated, 3 slots
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def reliability(y: np.ndarray, raw: np.ndarray, prob: np.ndarray) -> pd.DataFrame:
    """Per score-rank bin: parts, mean predicted probability, observed failure rate."""
    cuts = np.quantile(raw, EDGES)
    b = np.clip(np.searchsorted(cuts, raw, side="right") - 1, 0, len(EDGES) - 2)
    rows = [
        {"pred": prob[b == i].mean(), "obs": y[b == i].mean(), "n": int((b == i).sum())}
        for i in range(len(EDGES) - 1)
        if (b == i).any()
    ]
    return pd.DataFrame(rows)


def main() -> None:
    cols, cnt = kept_columns(), counts_with_flag()
    xt, yt, _ = load_features(sample_where("train", PASS_PCT), cols, cnt)
    spw = float((len(yt) - yt.sum()) / yt.sum())
    print(f"train: {len(yt):,} parts, {int(yt.sum()):,} failures, scale_pos_weight {spw:.1f}")
    model = XGBClassifier(random_state=SEED, scale_pos_weight=spw).fit(xt, yt)
    del xt

    xv, yv, tv = load_features("s.split = 'valid'", cols, cnt)
    raw_v = model.predict_proba(xv)[:, 1]
    del xv
    xs, ys, _ = load_features("s.split = 'test'", cols, cnt)
    raw_s = model.predict_proba(xs)[:, 1]
    del xs
    print(f"valid {len(yv):,} parts ({int(yv.sum())} failures), test {len(ys):,} ({int(ys.sum())})")

    def formula(p: np.ndarray) -> np.ndarray:
        odds = p / (1 - p) * (PASS_PCT / 100) / spw
        return odds / (1 + odds)

    order = np.argsort(tv.to_numpy())
    a, b = order[: len(order) // 2], order[len(order) // 2 :]  # earlier half fits, later checks
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit(raw_v[a]).reshape(-1, 1), yv[a])
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(raw_v[a], yv[a])
    variants = {
        "raw": lambda p: p,
        "formula": formula,
        "platt": lambda p: platt.predict_proba(logit(p).reshape(-1, 1))[:, 1],
        "isotonic": iso.predict,
    }
    sets = {
        "valid, later half": (yv[b], raw_v[b]),
        "test": (ys, raw_s),
    }

    rows = []
    rel = {}
    for sname, (y, raw) in sets.items():
        for vname, f in variants.items():
            p = f(raw)
            rows.append(
                {
                    "set": sname,
                    "probabilities": vname,
                    "mean predicted": f"{p.mean():.4%}",
                    "actual failure rate": f"{y.mean():.4%}",
                    "Brier x 1e3": f"{brier_score_loss(y, p) * 1e3:.3f}",
                    "Brier of base rate x 1e3": f"{y.mean() * (1 - y.mean()) * 1e3:.3f}",
                    "PR-AUC": f"{average_precision_score(y, p):.4f}",
                }
            )
            if vname != "isotonic":
                rel[(sname, vname)] = reliability(y, raw, p)
    t_cal = pd.DataFrame(rows)

    # thresholds: chosen on the full valid, reported on test
    thr_mcc, _ = best_mcc_threshold(yv, raw_v)
    thr_cost, _ = best_cost_threshold(yv, raw_v, COST_FP, COST_FN)
    p_star = COST_FP / (COST_FP + COST_FN)
    odds_star = p_star / (1 - p_star) * spw / (PASS_PCT / 100)
    thr_theory = odds_star / (1 + odds_star)  # raw score whose formula probability is p_star
    cost_none = {"valid": int(yv.sum()) * COST_FN, "test": int(ys.sum()) * COST_FN}
    rows = []
    for tname, thr in (("best MCC on valid", thr_mcc), ("best cost on valid", thr_cost),
                       (f"theory p >= {p_star:.2%}", thr_theory)):  # fmt: skip
        for sname, y, raw in (("valid", yv, raw_v), ("test", ys, raw_s)):
            flag = raw >= thr
            tn, fp, fn, tp = confusion_matrix(y, flag, labels=[0, 1]).ravel()
            cost = cost_at(y, raw, thr, COST_FP, COST_FN)
            rows.append(
                {
                    "threshold rule": tname,
                    "raw score cut": f"{thr:.4g}",
                    "set": sname,
                    "alert rate": f"{flag.mean():.3%}",
                    "TP": tp,
                    "FP": fp,
                    "FN": fn,
                    "recall": f"{tp / max(tp + fn, 1):.3f}",
                    "precision": f"{tp / max(tp + fp, 1):.3f}",
                    "MCC": f"{matthews_corrcoef(y, flag):.3f}",
                    "cost vs nothing": f"{cost / cost_none[sname]:.1%}",
                }
            )
    t_thr = pd.DataFrame(rows)
    print(md_table(t_cal), "\n", md_table(t_thr))
    plot(rel)
    write_report(t_cal, t_thr, yv, ys, spw, len(yt), int(yt.sum()), p_star)


def plot(rel: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    lo, hi = 5e-5, 0.6
    for ax, sname in zip(axes, ("valid, later half", "test"), strict=True):
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls=(0, (4, 3)))
        ax.text(hi / 1.5, hi / 2.6, "perfect", color=INK2, fontsize=9, ha="right", rotation=42)
        for v, c in COLORS.items():
            d = rel[(sname, v)]
            ax.plot(d.pred, d.obs, color=c, lw=2, marker="o", ms=8, mec="white", mew=1.5)
            dx, dy, ha = {"platt": (-8, 10, "right"), "formula": (8, -12, "left")}.get(
                v, (8, 0, "left")
            )
            ax.annotate(
                v, (d.pred.iloc[-1], d.obs.iloc[-1]), xytext=(dx, dy), textcoords="offset points",
                color=INK, fontsize=10, va="center", ha=ha,
            )  # fmt: skip
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi * 4)
        ax.set_ylim(lo, hi)
        ax.set_title(sname, color=INK, fontsize=12, loc="left")
        ax.set_xlabel("mean predicted probability in the bin", color=INK2)
        ax.grid(color=GRID, lw=0.6)
        ax.tick_params(colors=INK2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("observed failure rate in the bin", color=INK2)
    fig.suptitle(
        "Reliability: each point is a bin of parts ranked by score (8 bins, finer at the top)",
        color=INK, x=0.07, ha="left", fontsize=12,
    )  # fmt: skip
    fig.tight_layout()
    out = RESULTS / "figures" / "reliability.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


def write_report(t_cal, t_thr, yv, ys, spw, n_train, n_fail, p_star) -> None:
    text = [
        "# Calibration and thresholds",
        "",
        "Generated by `scripts/calibration_thresholds.py`. Model: default XGBoost on the route "
        f"flag, route counts and 702 raw columns; {n_train:,} training parts ({n_fail:,} "
        f"failures, 10% of passes), `scale_pos_weight` {spw:.1f}. Valid prevalence "
        f"{yv.mean():.3%}, test {ys.mean():.3%}. Test is read once, to report.",
        "",
        "## Calibration",
        "",
        "`formula` rescales the odds by (pass share kept) / `scale_pos_weight`, with no fitting. "
        "`platt` and `isotonic` are fitted on the earlier half of valid and checked on the later "
        "half of valid and on test. Brier is x 1000, lower is better; a constant guess of the "
        "base rate is the yardstick.",
        "",
        md_table(t_cal),
        "",
        "![reliability](figures/reliability.png)",
        "",
        "## Thresholds chosen on valid, reported on test",
        "",
        "Cost: 10 per false alarm, 500 per miss (Scania, an assumption). `cost vs nothing` is "
        "the cost relative to flagging no part; below 100% means flagging pays. The theory "
        f"rule flags when the calibrated probability is at least {p_star:.2%} "
        "(10 / (10 + 500)), using the `formula` probability.",
        "",
        md_table(t_thr),
        "",
        "With 728 valid and 964 test failures these figures are noisy, and the failure rate "
        "differs between valid and test.",
    ]
    (RESULTS / "calibration_thresholds.md").write_text("\n".join(text), encoding="utf-8")
    print("wrote report")


if __name__ == "__main__":
    main()

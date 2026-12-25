"""Which metrics move when only the prevalence changes?

Synthetic data: 10 informative Gaussian features, class 1 shifted by +0.5 in each, so the
signal is identical at every prevalence. Only the share of positives changes. The same
logistic regression is fitted at each prevalence; ROC-AUC, PR-AUC, MCC and accuracy are
measured on a separate test set. The MCC threshold is chosen on a validation set.
Three seeds per prevalence.

Writes docs/results/prevalence_experiment.md and docs/results/figures/prevalence_experiment.png.

Usage: uv run python scripts/experiments/prevalence_experiment.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score  # noqa: E402

from src.metrics import best_mcc_threshold  # noqa: E402
from src.my_dirs import RESULTS  # noqa: E402
from src.research.reporting import md_table  # noqa: E402

PREVALENCES = [0.5, 0.2, 0.05, 0.02, 0.006]
SEEDS = [0, 1, 2]
N = 200_000  # per set (train, valid, test): 0.6% still leaves about 1,200 positives in test
D, SHIFT = 10, 0.5
FIG = RESULTS / "figures" / "prevalence_experiment.png"
REPORT = RESULTS / "prevalence_experiment.md"

# Palette slots 1 to 3 of the reference palette (light); validated all-pairs.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"


def make(prev: float, n: int, rng: np.random.Generator):
    y = (rng.random(n) < prev).astype(int)
    x = rng.normal(size=(n, D)) + SHIFT * y[:, None]
    return x, y


def run(prev: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    (xt, yt), (xv, yv), (xs, ys) = (make(prev, N, rng) for _ in range(3))
    model = LogisticRegression(max_iter=1000).fit(xt, yt)
    sv, ss = model.decision_function(xv), model.decision_function(xs)
    thr, _ = best_mcc_threshold(yv, sv)
    flag = ss >= thr
    return {
        "prevalence": prev,
        "seed": seed,
        "ROC-AUC": roc_auc_score(ys, ss),
        "PR-AUC": average_precision_score(ys, ss),
        "MCC": matthews_corrcoef(ys, flag),
        "accuracy": float(np.mean(flag == ys)),
        "all-pass accuracy": 1 - ys.mean(),
        "test prevalence": ys.mean(),
    }


def plot(g: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID})
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    x = g.index.to_numpy()
    series = [("ROC-AUC", BLUE, "o"), ("PR-AUC", ORANGE, "s"), ("MCC", AQUA, "^")]
    ax.plot(x, x, color=INK_2, lw=1.5, ls=(0, (4, 3)), zorder=1)
    ax.text(
        0.04,
        0.2,
        "dashed: PR-AUC of a random\nscorer (equals prevalence)",
        color=INK_2,
        fontsize=9,
        va="center",
    )
    for name, color, marker in series:
        m, s = g[(name, "mean")].to_numpy(), g[(name, "std")].to_numpy()
        ax.fill_between(x, m - s, m + s, color=color, alpha=0.18, lw=0)
        ax.plot(x, m, color=color, lw=2, marker=marker, ms=8, mec="white", mew=1.5, label=name)
    # direct labels left of the first marker (rarest end), where the metrics separate most
    for name, _color, _marker in series:
        ax.text(
            x[-1] * 0.9,
            g[(name, "mean")].iloc[-1],
            name,
            color=INK,
            fontsize=10,
            fontweight="bold",
            ha="right",
            va="center",
        )
    ax.set_xscale("log")
    ax.set_xlim(0.003, 0.62)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(PREVALENCES)
    ax.set_xticklabels([f"{p:.1%}".replace(".0%", "%") for p in PREVALENCES])
    ax.minorticks_off()
    ax.set_xlabel("Prevalence of failures in the data (log scale; rarer to the left)", color=INK_2)
    ax.set_ylabel("Score on test data", color=INK_2)
    ax.tick_params(colors=INK_2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(
        "Same model, same signal: only the prevalence changes",
        color=INK,
        loc="left",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(loc="lower right", frameon=False, labelcolor=INK, fontsize=10)
    fig.text(
        0.01,
        0.005,
        "Synthetic data. Mean of 3 seeds, band = 1 standard deviation.",
        color=INK_2,
        fontsize=8,
    )
    FIG.parent.mkdir(exist_ok=True)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(FIG)


def main() -> None:
    rows = [run(p, s) for p in PREVALENCES for s in SEEDS]
    d = pd.DataFrame(rows)
    metrics = ["ROC-AUC", "PR-AUC", "MCC", "accuracy", "all-pass accuracy"]
    g = d.groupby("prevalence")[metrics].agg(["mean", "std"]).sort_index(ascending=False)
    plot(g)

    t = pd.DataFrame({"prevalence": [f"{p:.1%}" for p in g.index]})
    for m in metrics:
        t[m] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(g[(m, "mean")], g[(m, "std")], strict=True)]
    text = [
        "# Which metrics move with prevalence?",
        "",
        "Generated by `scripts/experiments/prevalence_experiment.py`. "
        "Synthetic data: 10 Gaussian features, "
        f"class 1 shifted by +{SHIFT} in each, so the signal is the same at every prevalence. "
        f"Same logistic regression each time, {N:,} parts per set (train, valid, test), 3 seeds. "
        "MCC and accuracy use the threshold that maximised MCC on the validation set.",
        "",
        "![Metrics against prevalence](figures/prevalence_experiment.png)",
        "",
        "Values are mean ± standard deviation over 3 seeds.",
        "",
        md_table(t),
        "",
    ]
    REPORT.write_text("\n".join(text), encoding="utf-8")
    print(g.round(3).to_string())


if __name__ == "__main__":
    main()

"""Figures for articles 1, 3, 4 and 5 of the Bosch blog series.

Numbers come from PROGRESS.md and docs/results/.

Run: uv run python scripts/make_blog_figures.py [output_dir]

The blog lives in a separate repo, so pass its image folder as output_dir.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("blog_figures")
OUT.mkdir(parents=True, exist_ok=True)

INK = "#1f2933"
MUTED = "#6b7785"
BLUE = "#2a6fb0"
GRAY = "#b8c0cc"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": INK,
    }
)


def clean(ax):
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRAY)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)


# Figure 1: failure rate, full training set vs the 10% working sample.
fig, ax = plt.subplots(figsize=(7, 2.6), dpi=160)
labels = ["Full training set\n(1,183,747 parts)", "Working sample\n(124,213 parts)"]
values = [0.581, 5.54]
bars = ax.barh(labels, values, color=[BLUE, GRAY], height=0.5)
ax.invert_yaxis()
for bar, v in zip(bars, values, strict=True):
    ax.text(v + 0.1, bar.get_y() + bar.get_height() / 2, f"{v}%", va="center", color=INK)
ax.set_xlim(0, 6.6)
clean(ax)
ax.set_title("Failure rate: why scores on the sample are not valid", loc="left", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "week1_failure_rate.png")
plt.close(fig)

# Figure 2: share of cells filled, outside source vs measured.
fig, ax = plt.subplots(figsize=(7, 3.2), dpi=160)
kinds = ["Numeric", "Categorical", "Date"]
claimed = [5, 1, 7]
measured = [18.9, 2.7, 17.8]
h = 0.34
ys = range(len(kinds))
b1 = ax.barh([y - h / 2 for y in ys], claimed, height=h, color=GRAY, label="NYC blog says")
b2 = ax.barh([y + h / 2 for y in ys], measured, height=h, color=BLUE, label="Measured in the files")
for bars, vals in ((b1, claimed), (b2, measured)):
    for bar, v in zip(bars, vals, strict=True):
        ax.text(
            v + 0.3,
            bar.get_y() + bar.get_height() / 2,
            f"{v}%",
            va="center",
            color=INK,
            fontsize=10,
        )
ax.set_yticks(list(ys))
ax.set_yticklabels(kinds)
ax.invert_yaxis()
ax.set_xlim(0, 22)
clean(ax)
ax.legend(frameon=False, loc="center right", labelcolor=INK)
ax.set_title("Share of cells that hold a value", loc="left", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "week1_fill_rate.png")
plt.close(fig)

# Figure 3 (week 3): failure rate by route through stations L3_S32 and L3_S33, train split.
# Numbers from docs/results/route_analysis.md.
fig, ax = plt.subplots(figsize=(7, 3.0), dpi=160)
labels = [
    "Visits S32, skips S33\n(4,264 parts)",
    "Visits both\n(9,660 parts)",
    "Visits S33 only\n(669,358 parts)",
    "Skips both\n(26,624 parts)",
]
values = [17.988, 0.621, 0.625, 0.650]
bars = ax.barh(labels, values, color=[BLUE, GRAY, GRAY, GRAY], height=0.55)
ax.invert_yaxis()
for bar, v in zip(bars, values, strict=True):
    ax.text(v + 0.25, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%", va="center", color=INK)
ax.set_xlim(0, 21)
clean(ax)
ax.set_title("Failure rate by route (training split)", loc="left", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "week3_route_failure_rate.png")
plt.close(fig)

# Figure 4 (article 4): PR-AUC against the share of passes kept, with and without failure weights.
# Numbers from docs/results/imbalance_comparison.md (valid split, default XGBoost).
fig, ax = plt.subplots(figsize=(7, 3.6), dpi=160)
shares = ["3%", "5%", "10%", "30%", "100%"]
no_weight = [0.0418, 0.0392, 0.0356, 0.0209, 0.0096]
full_weight = [0.0408, 0.0361, 0.0273]  # run at 10%, 30% and 100% only
ax.plot(range(5), no_weight, color=MUTED, lw=2, marker="s", ms=7, ls="--")
ax.plot(range(2, 5), full_weight, color=BLUE, lw=2, marker="o", ms=8)
ax.text(4.12, no_weight[-1], "No weight\n0.010", va="center", color=INK)
ax.text(4.12, full_weight[-1], "Full weight\n0.027", va="center", color=INK)
ax.text(2, full_weight[0] + 0.0022, "0.041", ha="center", color=INK)
ax.text(0, no_weight[0] + 0.0022, "0.042", ha="center", color=INK)
ax.axhline(0.0031, color=GRAY, lw=1)
ax.text(-0.2, 0.0040, "random ranking (0.003)", color=MUTED, fontsize=9)
ax.set_xticks(range(5), shares)
ax.set_xlim(-0.25, 5.0)
ax.set_ylim(0, 0.05)
ax.set_yticks([0, 0.01, 0.02, 0.03, 0.04, 0.05])
ax.tick_params(length=0, colors=MUTED)
ax.grid(axis="y", color="#e6e9ee", lw=0.8)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRAY)
ax.set_xlabel("Share of passing parts kept for training")
ax.set_title("PR-AUC on validation, default XGBoost", loc="left", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "bosch4_passes_kept.png")
plt.close(fig)
# Figure 5 (article 5): effect of each feature family, removed from the full set and added to the
# route columns. Numbers from docs/results/feature_ablation.md (valid split, 95% intervals).
remove = {
    "Path code": (0.0029, -0.0067, 0.0153),
    "Measurements": (0.0025, -0.0046, 0.0100),
    "Timing": (0.0019, -0.0050, 0.0099),
    "Time per line": (0.0007, -0.0046, 0.0070),
    "Route flag": (0.0006, -0.0049, 0.0069),
    "Station counts": (-0.0018, -0.0116, 0.0073),
    "Missing flags": (-0.0046, -0.0128, 0.0020),
}
add = {
    "Path code": (-0.0019, -0.0096, 0.0043),
    "Measurements": (-0.0087, -0.0197, 0.0048),
    "Timing": (-0.0119, -0.0230, -0.0035),
    "Time per line": (-0.0025, -0.0120, 0.0071),
    "Missing flags": (-0.0037, -0.0104, 0.0027),
}
fig, axes = plt.subplots(1, 2, figsize=(8, 3.9), dpi=160, sharex=True, sharey=True)
panels = (
    ("In the full set of all seven", remove),
    ("Added to route flag + station counts", add),
)
names = list(remove)
for ax, (title, data) in zip(axes, panels, strict=True):
    ax.axvline(0, color=MUTED, lw=1)
    for y, name in enumerate(names):
        if name not in data:
            ax.text(0.001, y, "already in the base", va="center", color=MUTED, fontsize=9)
            continue
        mid, lo, hi = data[name]
        color = BLUE if lo > 0 or hi < 0 else "#8d98a6"
        ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round")
        ax.plot(mid, y, marker="o", ms=8, color=color)
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlim(-0.025, 0.018)
    ax.set_xticks([-0.02, -0.01, 0, 0.01], ["−0.02", "−0.01", "0", "+0.01"])
    ax.tick_params(length=0)
    ax.grid(axis="x", color="#e6e9ee", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
axes[0].set_yticks(range(len(names)), names)
axes[0].invert_yaxis()
axes[1].text(-0.0119, names.index("Timing") - 0.22, "−0.012", ha="center", va="bottom", color=INK)
fig.supxlabel("Change in validation PR-AUC from having the family", color=MUTED, fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "bosch5_feature_families.png")
plt.close(fig)
print("wrote", OUT)

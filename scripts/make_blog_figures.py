"""Figures for the blog posts (weeks 1 and 3). Numbers come from PROGRESS.md and docs/results/.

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
print("wrote", OUT)

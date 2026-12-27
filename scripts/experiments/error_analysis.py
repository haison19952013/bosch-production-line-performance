"""Week 8.2: where does the XGBoost model fail, and could these columns do better?

Uses the scores of the XGBoost model on the four rolling blocks and its alert rule
(docs/results/operating_point.md). Parts:

- results by slice (special route = measured at L3_S32 and not at L3_S33; L1_S24; the rest), by
  lines visited and by block
- where the missed failures rank among the passes that were not flagged
- hindsight check outside the special route: the XGBoost model is refitted with labels of the same
  block added (5 folds; parts with the same start time stay together, so copies of a record never
  cross) and scores the held-out parts. This is not a usable model, it asks why the XGBoost model
  misses: if hindsight does not help, these columns do not hold the signal; if it helps a lot, the
  problem is drift. A second version adds the 109 timing columns
- clustering of failures in time (variance over mean of failures per 500 parts)
- repeat records among the errors (uses the Id gap, description only, never a feature)
- the 20 worst misses and the 20 most confident false alarms

Run again in week 8.1 for the new settings of the XGBoost model, with the same method and rules.

Descriptive only: the feature set was closed in 7.1 and nothing here changes the XGBoost model. Test
split never read. Writes docs/results/error_analysis.md.

Usage: uv run python scripts/experiments/error_analysis.py   (about 4 minutes)
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

from src.config import COST_FN, COST_FP
from src.features.tables import CATEGORICAL, counts_with_flag
from src.metrics import recall_at_rate
from src.model import working_model as wm
from src.model.calibration import theory_threshold
from src.my_dirs import PARQUET, RESULTS
from src.research import fold_data as fd
from src.research import fold_models as fm
from src.research.bootstrap import dispersion
from src.research.extra_features import load_timing
from src.research.neighbours import copy_flags
from src.research.reporting import md_table
from src.splits import load_timeline

THRESHOLD = theory_threshold(COST_FP, COST_FN)
N_SPLITS, WINDOW = 5, 500
SLICES = (
    "special route, code T2 or T4, not at S38",
    "special route, other code, not at S38",
    "special route, at S38",
    "elsewhere, at L1_S24",
    "elsewhere, not at L1_S24",
)


def load() -> pd.DataFrame:
    """Every evaluation part with its score, flag, slice, lines visited and repeat status."""
    df = pd.read_parquet(PARQUET / fm.SCORES)
    tl = load_timeline()
    df = df.merge(tl[["Id", "t_min", "t_max"]], on="Id")
    cnt = counts_with_flag().loc[df.Id].reset_index(drop=True)
    code = pd.read_parquet(CATEGORICAL, columns=["Id", "L3_S32_F3854"]).set_index("Id")
    df["code"] = code.L3_S32_F3854.loc[df.Id].fillna("none").to_numpy()
    df["route"] = cnt.route_flag == 1
    df["s24"], df["s38"] = cnt.cnt_L1_S24 > 0, cnt.cnt_L3_S38 > 0
    df["flag"] = df.p_alert >= THRESHOLD
    risky = df.code.isin(["T2", "T4"])
    df["slice"] = np.select(
        [df.route & df.s38, df.route & risky, df.route, df.s24],
        [SLICES[2], SLICES[0], SLICES[1], SLICES[3]],
        default=SLICES[4],
    )
    visited = {
        line: cnt.filter(like=f"cnt_{line}_").sum(axis=1) > 0 for line in ("L0", "L1", "L2", "L3")
    }
    df["lines"] = [
        "+".join(n for n, v in zip(visited, row, strict=True) if v) or "none"
        for row in np.stack(list(visited.values()), axis=1)
    ]
    # copies can sit in the unlabelled Kaggle test file; our own test split is left out
    pool = tl.loc[tl.split.isin(["train", "valid"]), ["Id", "t_min", "t_max"]]
    kaggle = pd.read_parquet(PARQUET / "test_date_summary.parquet", columns=list(pool.columns))
    pop = pd.concat([pool, kaggle], ignore_index=True)
    flags = copy_flags(pop).set_index(pop.Id).loc[df.Id].reset_index(drop=True)
    return pd.concat([df, flags], axis=1)


def hindsight(k: int) -> pd.DataFrame:
    """Out-of-fold scores of the model refitted with labels of block ``k``, parts off the route
    only."""
    d = fd.load_fold(k)
    a, b = fd.matrices(d)
    keep_a, keep_b = (a.route_flag == 0).to_numpy(), (b.route_flag == 0).to_numpy()
    a, b = a[keep_a].reset_index(drop=True), b[keep_b].reset_index(drop=True)
    ya, yb = d.y_train[keep_a], d.y_eval[keep_b]
    ids_a, ids_b = d.ids_train[keep_a], d.ids_eval[keep_b]
    del d  # four of these processes run at once, so free what is not needed
    timing = load_timing().astype("float32")
    ta = timing.loc[ids_a].reset_index(drop=True)
    tb = timing.loc[ids_b].reset_index(drop=True)
    del timing
    versions = {
        "XGBoost model columns": (a, b),
        "XGBoost model and timing columns": (
            pd.concat([a, ta], axis=1),
            pd.concat([b, tb], axis=1),
        ),
    }
    start = load_timeline().set_index("Id").t_min.loc[ids_b].to_numpy()
    sampled = (yb == 1) | (np.random.default_rng(k).random(len(yb)) < wm.POOL_PCT / 100)
    out = pd.DataFrame({"Id": ids_b, "fold": k + 1, "Response": yb})
    for name, (xa, xb) in versions.items():
        p = np.zeros(len(yb))
        folds = GroupKFold(N_SPLITS, shuffle=True, random_state=0).split(xb, yb, start)
        for fit, held in folds:
            fit = fit[sampled[fit]]
            x = pd.concat([xa, xb.iloc[fit]], ignore_index=True)
            y = np.concatenate([ya, yb[fit]])
            model = wm.fit(x, y)
            del x
            p[held] = model.predict(xb.iloc[held])
        out[name] = p
    return out


def outcome_row(name: str, g: pd.DataFrame, n_failures: int) -> dict:
    y, flag = g.Response == 1, g.flag
    return {
        "slice": name,
        "parts": f"{len(g):,}",
        "failures": f"{y.sum():,} ({y.sum() / n_failures:.1%})",
        "failure rate": f"{y.mean():.2%}",
        "caught": f"{(y & flag).sum():,} ({flag[y].mean():.0%})" if y.any() else "0",
        "missed": f"{(y & ~flag).sum():,}",
        "false alarms": f"{(~y & flag).sum():,}",
        "flagged parts that fail": f"{y[flag].mean():.1%}" if flag.any() else "none flagged",
    }


def by_block(df: pd.DataFrame) -> pd.DataFrame:
    """Failure rate, recall and precision per block, on and off the route and at L1_S24."""
    groups = {
        "special route": df.route,
        "elsewhere, at L1_S24": ~df.route & df.s24,
        "elsewhere, not at L1_S24": ~df.route & ~df.s24,
    }
    rows = []
    for name, mask in groups.items():
        blocks = [df[mask & (df.fold == f)] for f in range(1, 5)]
        rows.append(
            {
                "slice": name,
                "failure rate, blocks 1 to 4": ", ".join(
                    f"{g.Response.mean():.2%}" for g in blocks
                ),
                "caught, of failures": ", ".join(
                    f"{(g.flag & (g.Response == 1)).sum()}/{g.Response.sum()}" for g in blocks
                ),
                "flagged that fail": ", ".join(
                    f"{g.Response[g.flag].mean():.0%}" if g.flag.any() else "none flagged"
                    for g in blocks
                ),
            }
        )
    return pd.DataFrame(rows)


def hindsight_table(h: pd.DataFrame) -> pd.DataFrame:
    """PR-AUC as a multiple of the failure rate per block, and recall at 1% and 3% alerts."""
    rows = []
    blocks = [g for _, g in h.groupby("fold")]
    n = h.Response.sum()
    for name in ("XGBoost model", "XGBoost model columns", "XGBoost model and timing columns"):
        ap = [average_precision_score(g.Response, g[name]) for g in blocks]
        lift = [v / g.Response.mean() for v, g in zip(ap, blocks, strict=True)]
        caught = {
            r: sum(recall_at_rate(g.Response, g[name], r) * g.Response.sum() for g in blocks) / n
            for r in (0.01, 0.03)
        }
        rows.append(
            {
                "model": "XGBoost model as it is"
                if name == "XGBoost model"
                else f"with hindsight, {name}",
                "PR-AUC, blocks 1 to 4": ", ".join(f"{v:.4f}" for v in ap),
                "times the failure rate": ", ".join(f"{v:.1f}" for v in lift),
                "recall@1%": f"{caught[0.01]:.3f}",
                "recall@3%": f"{caught[0.03]:.3f}",
            }
        )
    return pd.DataFrame(rows)


def cluster_table(df: pd.DataFrame) -> pd.DataFrame:
    """Clustering of failures off the route, first records only (copies would add clumps)."""
    rows = []
    for f, g in df[~df.route & ~df.is_repeat].groupby("fold"):
        value, (low, high) = dispersion(g.Response.to_numpy(), g.t_min.to_numpy(), WINDOW)
        rows.append(
            {
                "block": f,
                "failures": f"{g.Response.sum():,}",
                "variance / mean": f"{value:.2f}",
                "range if spread at random": f"{low:.2f} to {high:.2f}",
            }
        )
    return pd.DataFrame(rows)


def repeat_table(df: pd.DataFrame) -> pd.DataFrame:
    y = df.Response == 1
    groups = {
        "caught failures": y & df.flag,
        "missed failures": y & ~df.flag,
        "false alarms": ~y & df.flag,
        "passes, not flagged": ~y & ~df.flag,
    }
    return pd.DataFrame(
        {
            "group": name,
            "parts": f"{m.sum():,}",
            "has a later record": f"{df.has_repeat[m].mean():.1%}",
            "is a later record": f"{df.is_repeat[m].mean():.1%}",
        }
        for name, m in groups.items()
    )


def part_list(g: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Id": g.Id,
            "block": g.fold,
            "p": g.p.map("{:.2%}".format),
            "route": np.where(g.route, "special", "usual"),
            "code at S32": g.code,
            "lines": g.lines,
            "at L1_S24": np.where(g.s24, "yes", ""),
            "at L3_S38": np.where(g.s38, "yes", ""),
            "time on the line": (g.t_max - g.t_min).map("{:.1f}".format),
            "repeat": np.select(
                [g.is_repeat, g.has_repeat], ["is a later record", "has a later record"], ""
            ),
        }
    )


def main() -> None:
    df = load()
    with ProcessPoolExecutor(fm.WORKERS) as pool:
        h = pd.concat(pool.map(hindsight, range(4)), ignore_index=True)
    h = h.merge(df[["Id", "p"]].rename(columns={"p": "XGBoost model"}), on="Id")
    y = df.Response == 1
    n_fail = int(y.sum())
    quiet = df[~df.flag].copy()
    quiet["rank"] = quiet.groupby("fold").p.rank(ascending=False, pct=True)
    share = {t: (quiet["rank"][quiet.Response == 1] <= t).mean() for t in (0.01, 0.1, 0.25, 0.5)}
    lines = df.groupby("lines").Response.sum().sort_values(ascending=False).index
    misses = df[y & ~df.flag].sort_values("p").head(20)
    alarms = df[~y & df.flag].sort_values("p", ascending=False).head(20)
    text = [
        "# Error analysis of the XGBoost model (week 8.2, model of week 8.1)",
        "",
        "Generated by `scripts/experiments/error_analysis.py`; its docstring holds the method. "
        f"Rolling folds, test not read; {len(df):,} parts, {n_fail:,} failures "
        f"({y.mean():.3%}). A part is flagged by the alert rule of the XGBoost model: the "
        f"probability, shifted to the recent failure rate, is at least {THRESHOLD:.2%}. The "
        "tables of single parts show the probability before the shift. "
        "Descriptive: the XGBoost model was not changed.",
        "",
        "## By slice",
        "",
        md_table(
            pd.DataFrame(
                [
                    *[outcome_row(s, df[df.slice == s], n_fail) for s in SLICES],
                    outcome_row("all special route", df[df.route], n_fail),
                    outcome_row("all elsewhere", df[~df.route], n_fail),
                    outcome_row("all parts", df, n_fail),
                ]
            )
        ),
        "",
        "## By block",
        "",
        md_table(by_block(df)),
        "",
        "## By lines visited",
        "",
        md_table(pd.DataFrame([outcome_row(s, df[df.lines == s], n_fail) for s in lines])),
        "",
        "## Do the missed failures look unusual?",
        "",
        "Share of the missed failures inside the highest-scored parts that were not flagged "
        "(ranked within each block). Without any signal the two columns would be equal.",
        "",
        md_table(
            pd.DataFrame(
                {"highest-scored": f"{t:.0%}", "of the missed failures": f"{v:.1%}"}
                for t, v in share.items()
            )
        ),
        "",
        "## Would labels from the same period help? (parts off the special route)",
        "",
        md_table(hindsight_table(h)),
        "",
        f"{len(h):,} parts, {h.Response.sum():,} failures. Hindsight adds four fifths of the "
        "block's own labels to the training parts, so it removes most of the drift. It is a "
        "diagnosis and not a usable model. Recall counts the top 1% or 3% of these parts per "
        "block.",
        "",
        "## Do the failures come in bursts? (off the special route, first records only)",
        "",
        md_table(cluster_table(df)),
        "",
        f"Failures per window of {WINDOW} parts in order of start time. Above the range means "
        "that failures cluster in time.",
        "",
        "## Repeat records among the errors",
        "",
        md_table(repeat_table(df)),
        "",
        "A later record has the same start time and an `Id` at most 3 higher (leakage risk 11). "
        "This is known only afterwards and must never be a feature.",
        "",
        "## The 20 worst misses",
        "",
        md_table(part_list(misses)),
        "",
        "## The 20 most confident false alarms",
        "",
        md_table(part_list(alarms)),
    ]
    (RESULTS / "error_analysis.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

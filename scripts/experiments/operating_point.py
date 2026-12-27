"""Week 7.2: which alert rule for the XGBoost model when the failure rate drifts?

Scores of the XGBoost model on the four rolling blocks (failure rate 0.3% to 0.9%). Each block is
cut into 10 batches by start time and a rule sees one batch at a time. Rules, simplest first:

1. theory          flag when the corrected probability is at least 10/510 = 1.96%
2. top 1%          flag the 1% of the batch with the highest scores
3. top 3%          the same with 3%
4. theory, shifted first shift the batch's log-odds so that their mean probability equals the
                   failure rate of the last 100,000 parts whose label is known when the batch
                   starts (a label is known one median time on the line after the last timestamp)

Choice, written before the results were seen: the lowest worst-block cost, where cost is 10 per
false alarm and 500 per miss, divided by the cost of flagging nothing in that block. If simpler
rules are within one paired-bootstrap standard error of the best worst-block cost, take the
simplest of them. The window of 100,000 is the primary setting; 50,000 and 200,000 are shown as a
sensitivity check only, and so is the best threshold in hindsight.

Run again in week 8.1 for the new settings of the XGBoost model, with the same rules and criterion.

Test split never read. Writes data/parquet/working_model_fold_scores.parquet (reused by later
steps) and docs/results/operating_point.md.

Usage: uv run python scripts/experiments/operating_point.py   (about 1 minute)
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef

from src.config import COST_FN, COST_FP, RECENT_PARTS
from src.metrics import best_cost_threshold
from src.model.calibration import theory_threshold
from src.model.operating_point import flag_top, follow_recent_rate, time_batches
from src.my_dirs import PARQUET, RESULTS
from src.research.fold_models import SCORES, WORKERS, fold_scores
from src.research.reporting import md_table
from src.splits import load_timeline, rolling_folds

THRESHOLD = theory_threshold(COST_FP, COST_FN)
N_BATCHES, OTHER_WINDOWS = 10, (50_000, 200_000)
RULES = ("theory", "top 1%", "top 3%", "theory, shifted")
N_BOOT = 1000


def relative_cost(y: np.ndarray, flag: np.ndarray) -> float:
    """Cost of the alerts divided by the cost of flagging nothing."""
    fp, fn = (flag & (y == 0)).sum(), (~flag & (y == 1)).sum()
    return float((COST_FP * fp + COST_FN * fn) / (COST_FN * y.sum()))


def add_rules(df: pd.DataFrame, tl: pd.DataFrame, delay: float) -> pd.DataFrame:
    """One flag column per rule, decided batch by batch."""
    pool = tl[tl.split.isin(["train", "valid"]) & tl.t_max.notna()]
    t_max, y = pool.t_max.to_numpy(), pool.Response.to_numpy()
    out = []
    for _, b in df.groupby(["fold", "batch"], sort=True):
        b, p, now = b.copy(), b.p.to_numpy(), b.t_min.min()
        b["theory"] = p >= THRESHOLD
        b["top 1%"], b["top 3%"] = flag_top(p, 0.01), flag_top(p, 0.03)
        for w in (RECENT_PARTS, *OTHER_WINDOWS):
            shifted, rate = follow_recent_rate(p, now, t_max, y, delay, w)
            name = "theory, shifted" if w == RECENT_PARTS else f"theory, shifted ({w:,})"
            b[name] = shifted >= THRESHOLD
            if w == RECENT_PARTS:
                b["trailing"], b["p_shifted"] = rate, shifted
        out.append(b)
    return pd.concat(out)


def bootstrap_worst(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Worst-block cost of every rule on shared resamples of the parts within each block."""
    rng = np.random.default_rng(0)
    worst = {r: np.zeros(N_BOOT) for r in RULES}
    for _, g in df.groupby("fold"):
        # a part is one of 2 x 2^4 kinds (label and flags), so resampling is a multinomial draw
        kinds = g.groupby(["Response", *RULES]).size()
        draws = rng.multinomial(len(g), kinds.to_numpy() / len(g), size=N_BOOT)
        label = kinds.index.get_level_values("Response").to_numpy()
        for r in RULES:
            flag = kinds.index.get_level_values(r).to_numpy().astype(bool)
            cost = COST_FP * (flag & (label == 0)) + COST_FN * (~flag & (label == 1))
            rel = draws @ cost / (COST_FN * (draws @ label))
            worst[r] = np.maximum(worst[r], rel)
    return worst


def main() -> None:
    with ProcessPoolExecutor(WORKERS) as pool:
        df = pd.concat(pool.map(fold_scores, range(4)), ignore_index=True)
    scores = df

    tl = load_timeline()
    delay = rolling_folds(tl)[0].delay
    df = df.merge(tl[["Id", "t_min"]], on="Id")
    df["batch"] = df.groupby("fold").t_min.transform(lambda t: time_batches(t, N_BATCHES))
    df = add_rules(df, tl, delay)
    blocks = [g for _, g in df.groupby("fold")]

    cost = {
        r: [relative_cost(g.Response.to_numpy(), g[r].to_numpy()) for g in blocks] for r in RULES
    }
    worst = {r: max(c) for r, c in cost.items()}
    best = min(worst, key=worst.get)
    boot = bootstrap_worst(df)
    se = {r: float(np.std(boot[r] - boot[best], ddof=1)) for r in RULES}
    chosen = next(r for r in RULES if worst[r] - worst[best] <= se[r])
    # later scripts alert at ``p_alert`` >= 10/510, so the file must hold the chosen rule
    if not chosen.startswith("theory"):
        raise ValueError(f"p_alert cannot express the rule {chosen}")
    alert = df.set_index("Id")["p_shifted" if chosen == "theory, shifted" else "p"]
    scores["p_alert"] = alert.loc[scores.Id].to_numpy()
    scores.to_parquet(PARQUET / SCORES, index=False)

    def row(name: str) -> dict:
        per = [relative_cost(g.Response.to_numpy(), g[name].to_numpy()) for g in blocks]
        y, flag = df.Response.to_numpy(), df[name].to_numpy()
        rates = df.groupby(["fold", "batch"])[name].mean()
        return {
            "rule": name,
            **{f"block {i + 1}": f"{c:.1%}" for i, c in enumerate(per)},
            "worst block": f"{max(per):.1%}",
            "pooled": f"{relative_cost(y, flag):.1%}",
            "flagged": f"{flag.mean():.2%}",
            "flagged per batch": f"{rates.min():.2%} to {rates.max():.2%}",
            "recall": f"{flag[y == 1].mean():.3f}",
            "precision": f"{y[flag].mean():.3f}",
            "MCC": f"{matthews_corrcoef(y, flag):.3f}",
        }

    main_rows = [
        {
            **row(r),
            "gap to best worst block (1 SE)": f"{worst[r] - worst[best]:.1%} ({se[r]:.1%})",
            "status": "**chosen**" if r == chosen else "",
        }
        for r in RULES
    ]
    calib = []
    for i, g in enumerate(blocks):
        y, p = g.Response.to_numpy(), g.p.to_numpy()
        thr, c = best_cost_threshold(y, p, COST_FP, COST_FN)
        calib.append(
            {
                "block": i + 1,
                "failure rate": f"{y.mean():.3%}",
                "mean prediction": f"{p.mean():.3%}",
                "trailing rate, range over batches": (
                    f"{g.trailing.min():.3%} to {g.trailing.max():.3%}"
                ),
                "mean after shift": f"{g.p_shifted.mean():.3%}",
                "best threshold in hindsight": f"{thr:.2%}",
                "cost at it": f"{c / (COST_FN * y.sum()):.1%}",
                "failure rate of parts flagged by theory": f"{y[g.theory].mean():.1%}",
                "their mean prediction": f"{p[g.theory].mean():.1%}",
            }
        )
    text = [
        "# Alert rule for the XGBoost model under drift (week 7.2, model of week 8.1)",
        "",
        "Generated by `scripts/experiments/operating_point.py`; its docstring holds the rules and "
        "the choice criterion, written before the run. Rolling folds, test not read; "
        f"{len(df):,} parts, {int(df.Response.sum()):,} failures. Cost: {COST_FP} per false "
        f"alarm, {COST_FN} per miss, as a share of the cost of flagging nothing (lower is "
        "better). Rules act on one batch at a time (10 per block, about 14,200 parts each).",
        "",
        "## Rules",
        "",
        md_table(pd.DataFrame(main_rows)),
        "",
        f"Lowest worst-block cost: {best}. Chosen (simplest rule within one standard error): "
        f"**{chosen}**. The standard error is that of the paired difference in worst-block cost "
        f"over {N_BOOT} resamples of the parts within blocks.",
        "",
        "## Drift and calibration",
        "",
        md_table(pd.DataFrame(calib)),
        "",
        "The hindsight threshold uses the block's own labels, so it is a lower bound and not a "
        "usable rule.",
        "",
        "## Sensitivity: length of the trailing window",
        "",
        md_table(pd.DataFrame([row(f"theory, shifted ({w:,})") for w in OTHER_WINDOWS])),
    ]
    (RESULTS / "operating_point.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

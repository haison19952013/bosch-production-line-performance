"""Week 8.2 follow-up: does retraining S more often catch failures that S misses?

The error analysis shows that labels from the same period would help a lot in block 1, which
points to a new failure pattern after the training data ended. Hindsight is not usable, but
retraining is. Each rolling block is cut into 10 batches and S (same columns, settings and seeds) is
refitted at the start of a batch on every part whose label is known by then: ``t_max`` earlier than
the batch start minus the label delay, the same purge as in ``src.splits.rolling_folds``. Policies:

- once per block: S fitted at the start of the block and then frozen, as in every report so far. The
  rolling folds already retrain S this way, so the question is how often to retrain, not whether
- twice or ten times per block, with batches by the time of the final check (``t_max``). This is the
  prediction moment of the project (roadmap, section 2)
- ten times per block, with batches by start time (``t_min``)

The first run had only batches by start time. That was too strict: it scored a part when the part
enters the line, up to 40 time units before its final check. The batches by final check were added
after that result was seen, with the same rule; both are reported.

Rule, written before the run: a policy is better than "once per block" if the paired-bootstrap
interval of the pooled PR-AUC difference is above 0, PR-AUC is not worse in at least 3 of 4 blocks and recall at
3% alerts does not fall. The first question is block 1. This does not change S by itself: a
retraining policy would have to be written into the final evaluation protocol.

Category levels stay as fitted at the start of the block. Test split never read. Writes
docs/results/retraining_probe.md and data/parquet/retraining_scores.parquet.

Usage: uv run python scripts/experiments/retraining_probe.py   (about 8 minutes)
Add "report" to rewrite the report from the saved scores (a few seconds).
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.calibration import theory_threshold
from src.features import SAMPLE_PASS_PCT, keep_part_sql, load_ids
from src.fold_data import S_PARAMS, score_seeds, working_model_fold
from src.fold_report import COST_FN, COST_FP, boot_ap, summary
from src.my_dirs import PARQUET, RESULTS
from src.operating_point import time_batches
from src.reporting import md_table
from src.splits import load_timeline, rolling_folds

SCORES = PARQUET / "retraining_scores.parquet"
N_BATCHES = 10
EVERY = tuple(range(N_BATCHES))
ONCE, OFTEN = "once per block", "ten times, at the final check"
POLICIES = {  # name -> (time that orders the batches, batches with a refit)
    ONCE: ("t_max", (0,)),
    "twice, at the final check": ("t_max", (0, 5)),
    OFTEN: ("t_max", EVERY),
    "ten times, at the start": ("t_min", EVERY),
}


def refit_scores(d, a, b, clock, t_max, delay) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batch of every part, scores of the model fitted at each batch, and new failures known."""
    batch = time_batches(clock, N_BATCHES)
    # the same training sample rule as S: every failure and the hashed 10% of the passes
    sampled = np.isin(d.ids_eval, load_ids(keep_part_sql(SAMPLE_PASS_PCT, "n"), d.ids_eval))
    fitted_at = np.zeros((N_BATCHES, len(b)))
    added = np.zeros(N_BATCHES, dtype=int)
    for i in range(N_BATCHES):
        known = sampled & (t_max < clock[batch == i].min() - delay)
        added[i] = d.y_eval[known].sum()
        x = pd.concat([a, b[known]], ignore_index=True)
        y = np.concatenate([d.y_train, d.y_eval[known]])
        later = batch >= i
        weight = float((y == 0).sum() / y.sum())
        fitted_at[i, later] = score_seeds(x, y, b[later], weight, **S_PARAMS)
    return batch, fitted_at, added


def block_scores(k: int) -> pd.DataFrame:
    """Scores of every policy for the parts of block ``k``."""
    d = working_model_fold(k)
    tl = load_timeline()
    delay = rolling_folds(tl)[k].delay
    times = tl.set_index("Id")[["t_min", "t_max"]].loc[d.ids_eval]
    a = pd.concat([d.x_train, d.cat_train], axis=1)
    b = pd.concat([d.x_eval, d.cat_eval], axis=1)
    out = pd.DataFrame({"Id": d.ids_eval, "fold": k + 1, "Response": d.y_eval})
    out["t_max"] = times.t_max.to_numpy()
    for clock in ("t_max", "t_min"):
        batch, fitted_at, added = refit_scores(
            d, a, b, times[clock].to_numpy(), times.t_max.to_numpy(), delay
        )
        for name, (order, starts) in POLICIES.items():
            if order == clock:
                last = np.array([max(s for s in starts if s <= i) for i in range(N_BATCHES)])
                out[name] = fitted_at[last[batch], np.arange(len(b))]
        if clock == "t_max":
            out["batch"], out["new_failures"] = batch, added[batch]
    return out


def main() -> None:
    with ProcessPoolExecutor(4) as pool:
        if "report" in sys.argv[1:]:
            df = pd.read_parquet(SCORES)
        else:
            df = pd.concat(pool.map(block_scores, range(4)), ignore_index=True)
            df.to_parquet(SCORES, index=False)
        y = df.Response.to_numpy()
        boot = boot_ap(pool, y, {n: df[n].to_numpy() for n in POLICIES})
    saved = pd.read_parquet(PARQUET / "working_model_fold_scores.parquet").set_index("Id").p
    gap = float(np.abs(saved.loc[df.Id].to_numpy() - df[ONCE]).max())
    blocks = [g for _, g in df.groupby("fold")]
    labels = [g.Response.to_numpy() for g in blocks]
    rows = {n: summary(y, labels, df[n].to_numpy()) for n in POLICIES}
    lines = []
    for n in list(POLICIES)[1:]:
        diff = boot[n] - boot[ONCE]
        low, high = np.quantile(diff, [0.025, 0.975])
        per = [
            average_precision_score(g.Response, g[n]) - average_precision_score(g.Response, g[ONCE])
            for g in blocks
        ]
        point = average_precision_score(y, df[n]) - average_precision_score(y, df[ONCE])
        not_worse = sum(v >= 0 for v in per)
        recall_ok = float(rows[n]["recall@3%"]) >= float(rows[ONCE]["recall@3%"])
        better = low > 0 and not_worse >= 3 and recall_ok
        lines.append(
            f"- **{n}** against once per block: {point:+.4f} pooled PR-AUC "
            f"(95% interval {low:+.4f} to {high:+.4f}), not worse in {not_worse} of 4 blocks, recall at 3% alerts "
            f"{'does not fall' if recall_ok else 'falls'}. By the rule: "
            f"**{'better' if better else 'not better'}**."
        )
    cut = theory_threshold(COST_FP, COST_FN)
    batches = [
        {
            "block": f,
            "batch": i + 1,
            "final check": f"{g.t_max.min():.0f} to {g.t_max.max():.0f}",
            "failures": g.Response.sum(),
            "new failures known": g.new_failures.iloc[0],
            **{
                f"caught, {n}": int(((g[n] >= cut) & (g.Response == 1)).sum())
                for n in (ONCE, OFTEN)
            },
            **{f"flagged, {n}": int((g[n] >= cut).sum()) for n in (ONCE, OFTEN)},
        }
        for (f, i), g in df.groupby(["fold", "batch"])
    ]
    text = [
        "# Does retraining S more often help? (week 8.2)",
        "",
        "Generated by `scripts/experiments/retraining_probe.py`; its docstring holds the method "
        f"and the rule, written before the run. Rolling folds, test not read; {len(df):,} parts, "
        f"{y.sum():,} failures, prevalence {y.mean():.3%}. Labels are used only once they are "
        'known. Check: largest difference between "once per block" and the saved scores of S '
        f"{gap:.1e}.",
        "",
        "## Policies",
        "",
        '"Once per block" is the usual rolling-fold setup: a new model at the start of each block, '
        "then frozen. The others also refit inside the block.",
        "",
        md_table(pd.DataFrame([{"training": n, **r} for n, r in rows.items()])),
        "",
        *lines,
        "",
        f"## By batch of final checks, at the {cut:.2%} rule",
        "",
        md_table(pd.DataFrame(batches)),
        "",
        '"New failures known" counts the failures of the block whose labels had arrived when the '
        "batch started.",
    ]
    (RESULTS / "retraining_probe.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

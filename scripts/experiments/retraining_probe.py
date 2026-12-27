"""Week 8.2 follow-up: does retraining the model more often catch failures that the model misses?

The error analysis shows that labels from the same period would help a lot in block 1, which
points to a new failure pattern after the training data ended. Hindsight is not usable, but
retraining is. Each rolling block is cut into 10 batches and the XGBoost model (same columns,
settings and seeds) is refitted at the start of a batch on every part whose label is known by then:
``t_max`` earlier than the batch start minus the label delay, the same purge as in
``src.splits.rolling_folds``. Policies:

- once per block: the XGBoost model fitted at the start of the block and then frozen, as in every
  report so far. The rolling folds already retrain the XGBoost model this way, so the question is
  how often to retrain, not whether
- twice or ten times per block, with batches by the time of the final check (``t_max``). This is the
  prediction moment of the project (roadmap, section 2)
- ten times per block, with batches by start time (``t_min``)

The first run had only batches by start time. That was too strict: it scored a part when the part
enters the line, up to 40 time units before its final check. The batches by final check were added
after that result was seen, with the same rule; both are reported.

Rule, written before the run: a policy is better than "once per block" if the paired-bootstrap
interval of the pooled PR-AUC difference is above 0, PR-AUC is not worse in at least 3 of 4 blocks
and recall at 3% alerts does not fall. The first question is block 1. This does not change the
XGBoost model by itself: a retraining policy would have to be written into the
final evaluation protocol.

Run again in week 8.1 for the new settings of the XGBoost model, with the same method and rules.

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

from src.config import COST_FN, COST_FP
from src.features.tables import keep_part_sql, load_ids
from src.metrics import cost_at
from src.model import working_model as wm
from src.model.calibration import theory_threshold
from src.model.operating_point import follow_recent_rate, time_batches
from src.my_dirs import PARQUET, RESULTS
from src.research import fold_data as fd
from src.research import fold_models as fm
from src.research.bootstrap import boot_ap
from src.research.reporting import md_table, summary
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
    # the same training pool as the XGBoost model: every failure and the hashed share of the passes
    sampled = np.isin(d.ids_eval, load_ids(keep_part_sql(wm.POOL_PCT, "n"), d.ids_eval))
    fitted_at = np.zeros((N_BATCHES, len(b)))
    added = np.zeros(N_BATCHES, dtype=int)
    for i in range(N_BATCHES):
        known = sampled & (t_max < clock[batch == i].min() - delay)
        added[i] = d.y_eval[known].sum()
        x = pd.concat([a, b[known]], ignore_index=True)
        y = np.concatenate([d.y_train, d.y_eval[known]])
        later = batch >= i
        model = wm.fit(x, y)
        del x  # four processes run at once
        fitted_at[i, later] = model.predict(b[later])
    return batch, fitted_at, added


def block_scores(k: int) -> pd.DataFrame:
    """Scores of every policy for the parts of block ``k``."""
    d = fd.load_fold(k)
    tl = load_timeline()
    delay = rolling_folds(tl)[k].delay
    times = tl.set_index("Id")[["t_min", "t_max"]].loc[d.ids_eval]
    a, b = fd.matrices(d)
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
    for name in POLICIES:
        out[f"alert, {name}"] = alert_scores(
            out[name].to_numpy(), out.t_max.to_numpy(), out.batch.to_numpy(), delay
        )
    return out


def alert_scores(p: np.ndarray, t: np.ndarray, batch: np.ndarray, delay: float) -> np.ndarray:
    """Scores after the shift of the alert rule, batch by batch of final checks ``t``."""
    tl = load_timeline()
    pool = tl[tl.split.isin(["train", "valid"]) & tl.t_max.notna()]
    t_max, y = pool.t_max.to_numpy(), pool.Response.to_numpy()
    out = np.empty(len(p))
    for i in np.unique(batch):
        rows = batch == i
        out[rows] = follow_recent_rate(p[rows], t[rows].min(), t_max, y, delay)[0]
    return out


def main() -> None:
    with ProcessPoolExecutor(fm.WORKERS) as pool:
        if "report" in sys.argv[1:]:
            df = pd.read_parquet(SCORES)
        else:
            df = pd.concat(pool.map(block_scores, range(4)), ignore_index=True)
            df.to_parquet(SCORES, index=False)
        y = df.Response.to_numpy()
        boot = boot_ap(pool, y, {n: df[n].to_numpy() for n in POLICIES})
    saved = pd.read_parquet(PARQUET / fm.SCORES).set_index("Id").p
    gap = float(np.abs(saved.loc[df.Id].to_numpy() - df[ONCE]).max())
    blocks = [g for _, g in df.groupby("fold")]
    labels = [g.Response.to_numpy() for g in blocks]
    rows = {n: summary(y, labels, df[n].to_numpy()) for n in POLICIES}
    cut = theory_threshold(COST_FP, COST_FN)
    for n in POLICIES:
        cost = cost_at(y, df[f"alert, {n}"].to_numpy(), cut, COST_FP, COST_FN)
        rows[n]["cost vs nothing"] = f"{cost / (COST_FN * y.sum()):.1%}"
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
            f"(95% interval {low:+.4f} to {high:+.4f}), not worse in {not_worse} of 4 blocks, "
            f"recall at 3% alerts {'does not fall' if recall_ok else 'falls'}. By the rule: "
            f"**{'better' if better else 'not better'}**."
        )
    batches = [
        {
            "block": f,
            "batch": i + 1,
            "final check": f"{g.t_max.min():.0f} to {g.t_max.max():.0f}",
            "failures": g.Response.sum(),
            "new failures known": g.new_failures.iloc[0],
            **{
                f"caught, {n}": int(((g[f"alert, {n}"] >= cut) & (g.Response == 1)).sum())
                for n in (ONCE, OFTEN)
            },
            **{f"flagged, {n}": int((g[f"alert, {n}"] >= cut).sum()) for n in (ONCE, OFTEN)},
        }
        for (f, i), g in df.groupby(["fold", "batch"])
    ]
    text = [
        "# Does retraining the XGBoost model more often help? (week 8.2, model of week 8.1)",
        "",
        "Generated by `scripts/experiments/retraining_probe.py`; its docstring holds the method "
        f"and the rule, written before the run. Rolling folds, test not read; {len(df):,} parts, "
        f"{y.sum():,} failures, prevalence {y.mean():.3%}. Labels are used only once they are "
        'known. Check: largest difference between "once per block" and the saved scores of the '
        "XGBoost model "
        f"{gap:.1e}.",
        "",
        "## Policies",
        "",
        '"Once per block" is the usual rolling-fold setup: a new model at the start of each block, '
        "then frozen. The others also refit inside the block. Cost uses the alert rule of the "
        "XGBoost model: at "
        "each batch of final checks the scores are shifted to the recent failure rate, then "
        f"compared with {cut:.2%}.",
        "",
        md_table(pd.DataFrame([{"training": n, **r} for n, r in rows.items()])),
        "",
        *lines,
        "",
        "## By batch of final checks, with the alert rule of the XGBoost model",
        "",
        md_table(pd.DataFrame(batches)),
        "",
        '"New failures known" counts the failures of the block whose labels had arrived when the '
        "batch started.",
    ]
    (RESULTS / "retraining_probe.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

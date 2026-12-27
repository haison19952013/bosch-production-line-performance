"""Week 8d.3: when should the model be retrained? The past is played in time order, batch by batch.

The stream holds every part that started after the first 40% of the train and valid parts (the four
evaluation blocks together), ordered by final check and cut into 40 batches. The first model knows
only what was known at the start. At the start of a batch the labels known by then may be used for a
new model (``t_max`` earlier than now minus the label delay).

Policies, simplest first:
- never:            keep the first model
- every 10, 5, 1:   a new model every so many batches
- on a warning:     when src/monitor.py would warn about the last batch (new routes, strange
                    numbers, unknown codes) or about the results of the model in use
- on a warning, gate; every batch, gate: the same, but only when a newer model would have beaten the
                    one in use on the last 100 known failures (higher PR-AUC and not a higher cost)

The monitor's checks of mean probability and alert rate are left out: they never warned in
monitoring_check.py and would need every model to score all its training parts.

All policies use the alert rule of the XGBoost model (shift to the recent failure rate, then 1.96%).
Choice, written before the run: the lowest cost over the whole stream; if simpler policies are
within one paired-bootstrap standard error of it, the simplest of those. The first 12 batches hold
the burst at L1_S24 that earlier reports found, so the cost is also shown without them; if the
choice differs there, both are reported.

Added after the first result was seen: how much of the gain is the luck of retraining at the right
moment. The same schedules are started at every possible batch, and "on a warning" is compared with
the same number of new models at random batches.

This is not a fresh test: the XGBoost model and the monitor were built on the same period. Test
split never read. Writes data/parquet/replay_scores.npz and docs/results/replay.md.

Usage: uv run python scripts/experiments/replay.py   (about 17 minutes)
A stopped run continues where it was: each model is saved in data/parquet/replay_parts_<settings>/
until all are done. Delete that folder after a change to the code or the data.
Add "report" to rewrite the report from the saved scores (under a minute).
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import CONFIG, COST_FN, COST_FP, RECENT_PARTS
from src.features.featurize import encode_categories
from src.features.parts import strange_limits
from src.features.tables import (
    CATEGORICAL,
    category_value_counts,
    counts_with_flag,
    fit_category_codes,
    keep_part_sql,
    kept_columns,
    load_features,
    load_ids,
    raw_numeric_columns,
    value_ranges,
)
from src.manifest import sha256_json
from src.metrics import average_precision
from src.model import working_model as wm
from src.model.calibration import theory_threshold
from src.model.monitoring import build_reference, check_batch, station_columns
from src.model.operating_point import match_mean, time_batches, trailing_failure_rate
from src.my_dirs import PARQUET, RESULTS
from src.research.fold_models import SCORES, WORKERS
from src.research.replay import Policy, Stream, cost, replay
from src.research.reporting import md_table
from src.splits import load_timeline, pool_positions, rolling_folds

OUT = PARQUET / "replay_scores.npz"
PARTS = PARQUET / f"replay_parts_{sha256_json(CONFIG)[:8]}"
N = 40
BURST_ENDS = 12  # batches up to time 803: started by 752 (block 1) plus about 40 on the line
CUT = theory_threshold(COST_FP, COST_FN)
N_BOOT = 2000
N_RANDOM = 4000
POLICIES = {
    "never": Policy(),
    "every 10 batches": Policy(every=10),
    "every 5 batches": Policy(every=5),
    "every batch": Policy(every=1),
    "on a warning": Policy(on_warning=True),
    "on a warning, gate": Policy(on_warning=True, gate=True),
    "every batch, gate": Policy(every=1, gate=True),
}
DATA_CHECKS = {"new routes", "strange numbers", "unknown codes"}
W = {}  # what each worker process keeps in memory


def timeline() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, float]:
    """Pool parts by Id, batch per part (-1 before the stream), start of each batch, label delay."""
    tl = load_timeline()
    fold = rolling_folds(tl)[0]
    pool = tl.iloc[pool_positions(tl)].reset_index(drop=True)
    stream = (pool.t_min > fold.origin).to_numpy()
    batch = np.full(len(pool), -1)
    batch[stream] = time_batches(pool.t_max[stream], N)
    now = pool.t_max.groupby(batch).min().loc[0:].to_numpy().copy()
    now[0] = fold.origin  # so that the first model is exactly the model of the first fold
    return pool, batch, now, fold.delay


def strange_parts(ids: np.ndarray) -> np.ndarray:
    """Ids of parts with a number far outside the training range."""
    names = raw_numeric_columns()
    low, high = strange_limits(value_ranges(), names)
    found = []
    path = PARQUET / "train_numeric.parquet"
    for b in pq.ParquetFile(path).iter_batches(100_000, columns=["Id", *names]):
        d = b.to_pandas()
        v = d[names].to_numpy(dtype="float32")
        found.append(d.Id[((v < low) | (v > high)).any(axis=1)])
    found = pd.concat(found)
    return found[found.isin(ids)].to_numpy()


def load_worker() -> None:
    pool, batch, now, delay = timeline()
    ids = pool.Id.to_numpy()
    cnt = counts_with_flag()
    keep = keep_part_sql(wm.POOL_PCT, "n")
    origin = float(pool.t_min[batch < 0].max())
    where = f"{keep} or s.t_min > {origin!r}"
    x, y, _ = load_features(where, kept_columns(), cnt, ids)
    names = wm.category_candidates(load_timeline())
    codes = pq.read_table(CATEGORICAL, columns=["Id", *names]).to_pandas().set_index("Id")
    visits = cnt.loc[ids, station_columns(cnt)].to_numpy() > 0
    x_ids = load_ids(where, ids)
    W.update(
        pool=pool, batch=batch, now=now, delay=delay, x=x, y=y, names=names,
        codes=codes.loc[x_ids], at=pd.Index(ids).get_indexer(x_ids),
        sampled=np.isin(x_ids, load_ids(keep, ids)),
        stations=[c.removeprefix("cnt_") for c in station_columns(cnt)],
        route=visits @ (1 << np.arange(visits.shape[1], dtype="int64")),
        strange=np.isin(ids, strange_parts(ids)),
    )  # fmt: skip


def one_model(i: int) -> int:
    """Fit the model of the start of batch ``i``; save its scores and warnings from there on."""
    pool, batch, x, at = W["pool"], W["batch"], W["x"], W["at"]
    known = (pool.t_max < W["now"][i] - W["delay"]).to_numpy()
    counts = category_value_counts(pool.Id.to_numpy()[known], columns=W["names"])
    levels = fit_category_codes(counts)
    encoded = encode_categories(W["codes"], levels)
    rows = W["sampled"] & known[at]
    model = wm.fit(pd.concat([x[rows], encoded[rows]], axis=1).reset_index(drop=True), W["y"][rows])
    rare = np.zeros(len(at), dtype=bool)
    for c in levels:
        rare |= W["codes"][c].notna().to_numpy() & encoded[f"cat_{c}"].isna().to_numpy()
    seen = pd.DataFrame({"route": W["route"][known], "p": 0.0})
    reference = build_reference(
        seen, pool.t_min.to_numpy()[known], W["stations"], ([], [], []), CUT
    )
    p, warned = np.full(len(at), np.nan), np.zeros(N, dtype=bool)
    for b in range(i, N):
        r = np.flatnonzero(batch[at] == b)
        p[r] = model.predict(pd.concat([x.iloc[r], encoded.iloc[r]], axis=1))
        look = pd.DataFrame(
            {"route": W["route"][at[r]], "strange": W["strange"][at[r]],
             "unknown_code": rare[r], "p": p[r]}
        )  # fmt: skip
        warned[b] = any(
            c.status == "warn" and c.name in DATA_CHECKS for c in check_batch(look, reference, CUT)
        )
    part = PARTS / f"{i:02}.part.npz"
    np.savez(part, p=p[batch[at] >= 0], warned=warned)
    part.replace(PARTS / f"{i:02}.npz")  # so that a stopped run leaves no half file
    return i


def fit_all() -> None:
    pool, batch, *_ = timeline()
    PARTS.mkdir(exist_ok=True)
    files = [PARTS / f"{i:02}.npz" for i in range(N)]
    todo = [i for i in range(N) if not files[i].exists()]
    print(f"{N - len(todo)} of {N} models are already done", flush=True)
    if todo:
        with ProcessPoolExecutor(WORKERS, initializer=load_worker) as workers:
            for i in workers.map(one_model, todo):
                print(f"model {i + 1} of {N}", flush=True)
    done = [np.load(f) for f in files]
    p, warned = (np.stack([d[k] for d in done]) for k in ("p", "warned"))
    np.savez(OUT, ids=pool.Id.to_numpy()[batch >= 0], p=p, warned=warned)


def shifted_alerts(p: np.ndarray, batch: np.ndarray, rates: np.ndarray) -> np.ndarray:
    """Alerts of every model by the rule of the model; False where a model may not be used."""
    out = np.zeros(p.shape, dtype=bool)
    rows = [np.flatnonzero(batch == b) for b in range(N)]
    for m in range(N):
        for b in range(m, N):
            out[m, rows[b]] = match_mean(p[m, rows[b]], rates[b]) >= CUT
    return out


def boot_costs(y: np.ndarray, alerts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Relative cost of every policy on shared resamples of the parts."""
    kinds = pd.DataFrame({"y": y, **alerts}).groupby(["y", *alerts]).size()
    draws = np.random.default_rng(0).multinomial(len(y), kinds.to_numpy() / len(y), size=N_BOOT)
    label = kinds.index.get_level_values("y").to_numpy()
    out = {}
    for n in alerts:
        flag = kinds.index.get_level_values(n).to_numpy().astype(bool)
        each = COST_FP * (flag & (label == 0)) + COST_FN * (~flag & (label == 1))
        out[n] = draws @ each / (COST_FN * (draws @ label))
    return out


def compare(y: np.ndarray, p: dict, alerts: dict) -> tuple[list[dict], str]:
    """One row per policy, and the policy that the rule in the docstring picks."""
    boot = boot_costs(y, alerts)
    rel = {n: cost(y, a) / (COST_FN * y.sum()) for n, a in alerts.items()}
    best = min(rel, key=rel.get)
    se = {n: float(np.std(boot[n] - boot[best], ddof=1)) for n in rel}
    chosen = next(n for n in rel if rel[n] - rel[best] <= se[n])
    rows = []
    for n in rel:
        low, high = np.quantile(boot[n] - boot["never"], [0.025, 0.975])
        change = f"{rel[n] - rel['never']:+.1%} ({low:+.1%} to {high:+.1%})"
        rows.append(
            {
                "policy": f"**{n}**" if n == chosen else n,
                "cost vs nothing": f"{rel[n]:.1%}",
                "change from never (95% interval)": "" if n == "never" else change,
                "caught": f"{(alerts[n] & (y == 1)).sum():,} of {y.sum():,}",
                "false alarms": f"{(alerts[n] & (y == 0)).sum():,}",
                "PR-AUC": f"{average_precision(y, p[n]):.4f}",
            }
        )
    return rows, chosen


def luck(y: np.ndarray, b: np.ndarray, alert: np.ndarray, warned_at: list[int]) -> list[dict]:
    """Relative cost when the moments of the new models are moved, not only their number."""
    part = np.zeros((N, N))  # cost of batch k with model m, as a share of flagging nothing
    for m in range(N):
        for k in range(m, N):
            r = b == k
            part[m, k] = cost(y[r], alert[m, r]) / (COST_FN * y.sum())

    def total(moments) -> float:
        used = np.where(np.isin(np.arange(N), moments), np.arange(N), 0)
        return part[np.maximum.accumulate(used), np.arange(N)].sum()

    def line(name: str, values: list[float]) -> dict:
        low, middle, high = np.quantile(values, [0, 0.5, 1])
        return {"new models": name, "lowest cost": f"{low:.1%}", "middle": f"{middle:.1%}",
                "highest cost": f"{high:.1%}"}  # fmt: skip

    rng = np.random.default_rng(0)
    k = len(warned_at)
    drawn = [total(rng.choice(np.arange(1, N), k, replace=False)) for _ in range(N_RANDOM)]
    as_good = np.mean(np.array(drawn) <= total(warned_at))
    single = {i + 1: total([i]) for i in range(1, N)}
    best = min(single, key=single.get)
    return [
        *(line(f"every {e} batches, every possible start",
               [total(range(s, N, e)) for s in range(1, e + 1)]) for e in (10, 5, 3, 2)),
        line(f"{k} at random batches ({as_good:.1%} of the draws are as good as on a warning)",
             drawn),
        line(f"only one, at batch {best} (the best single moment)", [single[best]]),
        line(f"only one, at batch {best - 1}", [single[best - 1]]),
        line(f"on a warning, without the one at batch {best}",
             [total([i for i in warned_at if i != best - 1])]),
    ]  # fmt: skip


def main() -> None:
    if "report" not in sys.argv[1:]:
        fit_all()
    saved = np.load(OUT)
    pool, batch, now, delay = timeline()
    p, warned = saved["p"], saved["warned"]
    t_max, y_pool = pool.t_max.to_numpy(), pool.Response.to_numpy()
    rates = np.array([trailing_failure_rate(t_max, y_pool, t, delay, RECENT_PARTS) for t in now])
    here = batch >= 0
    if not np.array_equal(saved["ids"], pool.Id.to_numpy()[here]):
        raise ValueError("the saved scores belong to other parts; run without 'report'")
    y, b = y_pool[here], batch[here]
    alert = shifted_alerts(p, b, rates)
    s = Stream(b, t_max[here], y, now, delay, p, alert, warned)

    old = pd.read_parquet(PARQUET / SCORES).set_index("Id")
    first = old[old.fold == 1].p
    where = pd.Index(saved["ids"]).get_indexer(first.index)
    gap = float(np.nanmax(np.abs(p[0, where] - first.to_numpy())))

    runs = {n: replay(s, policy) for n, policy in POLICIES.items()}
    each = np.arange(len(y))
    p_used = {n: p[used[b], each] for n, (used, _) in runs.items()}
    a_used = {n: alert[used[b], each] for n, (used, _) in runs.items()}
    rows, chosen = compare(y, p_used, a_used)
    for r, (_, why) in zip(rows, runs.values(), strict=True):
        r["new models"] = sum(w != "" for w in why)
    late = b >= BURST_ENDS
    rows_late, chosen_late = compare(
        y[late], {n: v[late] for n, v in p_used.items()}, {n: v[late] for n, v in a_used.items()}
    )
    reasons = [
        {"policy": n, "new model at batch (reason)": ", ".join(
            f"{i + 1} ({w})" for i, w in enumerate(why) if w)}
        for n, (_, why) in runs.items() if POLICIES[n].on_warning or POLICIES[n].gate
    ]  # fmt: skip
    shown = ("never", "every 10 batches", "every batch", "on a warning", "on a warning, gate")
    by_batch = []
    for i in range(N):
        r = b == i
        by_batch.append(
            {
                "batch": i + 1,
                "final checks": f"{s.t_max[r].min():.0f} to {s.t_max[r].max():.0f}",
                "failures": y[r].sum(),
                "failure rate": f"{y[r].mean():.2%}",
                "recent rate known": f"{rates[i]:.2%}",
                **{f"caught, {n}": (a_used[n][r] & (y[r] == 1)).sum() for n in shown},
            }
        )
    text = [
        "# When should the XGBoost model be retrained? A replay of the past (week 8d.3)",
        "",
        "Generated by `scripts/experiments/replay.py`; its docstring holds the policies and the "
        f"rule, written before the run. {len(y):,} parts in {N} batches by final check, "
        f"{y.sum():,} failures, prevalence {y.mean():.3%}. Test not used, but this is not a fresh "
        "test either: the XGBoost model and the monitor were built on this period. Check: largest "
        "difference "
        f"between the first model and the saved scores of block 1 {gap:.1e}.",
        "",
        "## Policies over the whole stream",
        "",
        md_table(pd.DataFrame(rows)),
        "",
        "Chosen by the rule (lowest cost, or the simplest within one standard error): "
        f"**{chosen}**. The intervals resample parts, so they do not show how much depends on "
        "single episodes.",
        "",
        f"## Without the first {BURST_ENDS} batches, which hold the S24 burst",
        "",
        "The same runs, counted from batch "
        f"{BURST_ENDS + 1} on: {late.sum():,} parts, {y[late].sum():,} failures.",
        "",
        md_table(pd.DataFrame(rows_late)),
        "",
        f"The rule would choose here: **{chosen_late}**.",
        "",
        "## Why the monitor or the gate asked for a new model",
        "",
        md_table(pd.DataFrame(reasons)),
        "",
        "## How much is luck? (added after the result was seen)",
        "",
        "Cost against flagging nothing when the new models come at other moments. For one fixed "
        "choice the three columns are equal.",
        "",
        md_table(
            pd.DataFrame(
                luck(
                    y, b, alert, np.flatnonzero([w != "" for w in runs["on a warning"][1]]).tolist()
                )
            )
        ),
        "",
        "## Batch by batch",
        "",
        md_table(pd.DataFrame(by_batch)),
    ]
    (RESULTS / "replay.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

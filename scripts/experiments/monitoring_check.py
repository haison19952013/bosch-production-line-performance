"""Week 8d.2: does src/monitor.py stay quiet on real batches and warn about planted faults?

For each rolling fold a model is trained on the fold's training parts, with its monitoring
reference. The evaluation block that follows is cut into 10 batches by start time, and each batch is
checked as it is and again with one planted fault. The limits come from the training period and from
constants in src/model/monitoring.py. The constants were fixed before this script was run, but after
a first look at the same batches, so the number of false warnings on new data may be higher.

The results check is replayed on the saved fold scores: at the start of each batch it sees only the
parts of the blocks whose label is known by then.

Test split never used. Writes docs/results/monitoring_check.md. The four models are kept in
models/monitoring_check/ (git-ignored) and used again; delete them after a change to the XGBoost
model.

Usage: uv run python scripts/experiments/monitoring_check.py   (4 minutes the first time, then 1)
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.config import CONFIG, RECENT_PARTS
from src.features.featurize import build_features
from src.features.parts import iter_parts
from src.features.tables import CATEGORICAL
from src.model.bundle import load_bundle
from src.model.monitoring import (
    MARGIN,
    MIN_FAILURES,
    MIN_VALUES,
    check_batch,
    check_results,
    count_bins,
    describe,
    psi,
)
from src.model.operating_point import time_batches, trailing_failure_rate
from src.my_dirs import MODELS, PARQUET, RESULTS
from src.research.fold_models import SCORES, WORKERS
from src.research.reporting import md_table
from src.splits import assert_no_test, load_timeline, rolling_folds
from src.train import code_version, train

N_BATCHES = 10
SHIFTED = "L1_S24_F1844"
FAULTS = {
    "none": "no fault",
    "lose S33": "every L3_S33 measurement is missing",
    "lose S24": "every L1_S24 measurement is missing",
    "shift S24": f"`{SHIFTED}` is one standard deviation too high",
    "unit S30": "every L3_S30 number is 10 times too large",
    "codes": "codes arrive as `2` instead of `T2`",
}


def plant(fault: str, parts: pd.DataFrame, sd: float) -> pd.DataFrame:
    out = parts.copy()
    if fault.startswith("lose"):
        out.loc[:, [c for c in out if f"_{fault[5:]}_" in c]] = np.nan
    elif fault == "shift S24":
        out[SHIFTED] += sd
    elif fault == "unit S30":
        out.loc[:, [c for c in out if "_S30_" in c]] *= 10
    elif fault == "codes":
        for c in out.select_dtypes(exclude="number"):
            out[c] = out[c].str.removeprefix("T")
    return out


def fold_bundle(k: int):
    folder = MODELS / "monitoring_check" / f"fold_{k + 1}"
    if not folder.exists():
        config = {**CONFIG, "training": {**CONFIG["training"], "window": f"fold {k + 1}"}}
        train(config, folder, code_version(allow_dirty=True))
    (saved,) = (folder / CONFIG["name"]).iterdir()
    return load_bundle(saved)


def check_fold(k: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Checks per batch and fault, lost stations found by the route check, and PSI per batch."""
    bundle = fold_bundle(k)
    tl = load_timeline()
    block = tl.iloc[rolling_folds(tl)[k].evaluate]
    assert_no_test(block.split)
    batch = pd.Series(time_batches(block.t_min, N_BATCHES), index=block.Id)
    raw = [
        p[p.Id.isin(batch.index)]
        for p in iter_parts([PARQUET / "train_numeric.parquet", CATEGORICAL], bundle.spec)
    ]
    raw = pd.concat(raw, ignore_index=True)
    sd = float(raw[SHIFTED].std())
    reference, threshold = bundle.reference, bundle.alert["threshold"]
    columns = list(reference["columns"])
    edges = [np.array(v["edges"], "float32") for v in reference["columns"].values()]
    past = np.array([v["counts"] for v in reference["columns"].values()])
    checks, lost, moved = [], [], []
    for b, parts in raw.groupby(batch.loc[raw.Id].to_numpy()):
        parts = parts.reset_index(drop=True)
        for fault in FAULTS:
            bad = plant(fault, parts, sd)
            x = build_features(bad, bundle.spec)
            rows = describe(bad, x, bundle.spec, bundle.ranges).assign(p=bundle.model.predict(x))
            for c in check_batch(rows, reference, threshold):
                checks.append((k + 1, b, fault, c.name, c.status, c.value, c.low, c.high))
            if fault != "none":
                continue
            counts = count_bins(x, columns, edges)
            enough = (counts.sum(axis=1) >= MIN_VALUES) & (past.sum(axis=1) >= MIN_VALUES)
            moved.append((k + 1, b, int((psi(counts, past)[enough] > 0.25).sum()), enough.sum()))
            limit = next(c.high for c in check_batch(rows, reference, threshold))
            for i, station in enumerate(reference["stations"]):
                bit = 1 << i
                share = (rows.route & bit > 0).mean()
                new = ~(rows.route & ~bit).isin(reference["routes"])
                lost.append((station, share, new.mean() > limit))
    return (
        pd.DataFrame(checks, columns="block batch fault check status value low high".split()),
        pd.DataFrame(lost, columns=["station", "share", "found"]),
        pd.DataFrame(moved, columns=["block", "batch", "moved", "columns"]),
    )


def replay_results() -> pd.DataFrame:
    """The results check at the start of every batch, with the labels known by then."""
    tl = load_timeline()
    delay = rolling_folds(tl)[0].delay
    scores = pd.read_parquet(PARQUET / SCORES).merge(tl[["Id", "t_min", "t_max"]], on="Id")
    pool = tl[tl.split.isin(["train", "valid"]) & tl.t_max.notna()]
    rows = []
    for fold, g in scores.groupby("fold"):
        for b, part in g.groupby(time_batches(g.t_min, N_BATCHES)):
            now = part.t_min.min()
            recent = trailing_failure_rate(pool.t_max, pool.Response, now, delay, RECENT_PARTS)
            known = scores[scores.t_max < now - delay]
            ratio, recall = check_results(
                known.Response.to_numpy(), known.p.to_numpy(), known.t_max.to_numpy()
            )
            rows.append(
                {
                    "block": fold,
                    "batch": b + 1,
                    "time": f"{now:.0f}",
                    "failure rate of this batch (not known yet)": f"{part.Response.mean():.2%}",
                    "recent failure rate": f"{recent:.2%}",
                    "real / predicted": "" if ratio.value is None else f"{ratio.value:.2f}",
                    "check of the ratio": ratio.status,
                    "recall in the top 1%": "" if recall.value is None else f"{recall.value:.2f}",
                    "check of the recall": recall.status,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    with ProcessPoolExecutor(WORKERS) as pool:
        replay = pool.submit(replay_results)
        checks, lost, moved = (
            pd.concat(t) for t in zip(*pool.map(check_fold, range(4)), strict=True)
        )
        replay = replay.result()
    names = list(dict.fromkeys(checks.check))
    warned = checks.assign(warn=checks.status == "warn").pivot_table(
        index=["fault", "block", "batch"], columns="check", values="warn", aggfunc="any"
    )
    real = checks[checks.fault == "none"]
    quiet = [
        {
            "check": n,
            "smallest value": f"{g.value.min():.2%}",
            "largest value": f"{g.value.max():.2%}",
            "limits, over the four models": f"{g.low.min():.2%} to {g.high.max():.2%}",
            "batches with a warning": f"{(g.status == 'warn').sum()} of {len(g)}",
        }
        for n, g in ((n, real[real.check == n]) for n in names)
    ]
    seen = [f"block {r.block} batch {r.batch + 1} ({r.check})" for r in real.itertuples()
            if r.status == "warn"]  # fmt: skip
    planted = [
        {
            "fault": text,
            **{n: f"{warned.loc[fault][n].sum()}" for n in names},
            "any warning": f"{warned.loc[fault].any(axis=1).sum()} of {len(warned.loc[fault])}",
        }
        for fault, text in FAULTS.items()
    ]
    used = lost[lost.share >= 0.01].groupby("station").agg(
        batches=("found", "size"), share=("share", "mean"), found=("found", "mean")
    )  # fmt: skip
    groups = [
        ("in at least 90% of the batches", used.found >= 0.9),
        ("in some batches", (used.found > 0) & (used.found < 0.9)),
        ("never", used.found == 0),
    ]
    stations = [
        {"loss noticed": name, "stations": len(used[m]), "which": ", ".join(used[m].index)}
        for name, m in groups
    ]
    text = [
        "# Does the monitoring work? (week 8d.2)",
        "",
        "Generated by `scripts/experiments/monitoring_check.py`; its docstring has the method. "
        "Four models, each checked on the 10 batches (about 14,200 parts each) that follow its "
        "training period. Test not used. The limits were chosen after a first look at the same "
        "batches, so new data may give more false warnings.",
        "",
        "## Real batches",
        "",
        md_table(pd.DataFrame(quiet)),
        "",
        f"Warnings: {', '.join(seen) or 'none'}.",
        "",
        "The ranges for strange numbers come from the train split (the first 75% of these parts), "
        "so blocks 1 and 2 cannot show how often that check warns by mistake.",
        "",
        "## Planted faults",
        "",
        "Number of batches with a warning, out of 40. The first row has no fault.",
        "",
        md_table(pd.DataFrame(planted)),
        "",
        "## Losing one station completely",
        "",
        "Which stations the check of new routes notices, in batches where at least 1% of the parts "
        "visit the station.",
        "",
        md_table(pd.DataFrame(stations)),
        "",
        "## Why column values do not warn",
        "",
        f"With the usual limit (PSI above 0.25), between {moved.moved.min()} and "
        f"{moved.moved.max()} columns per batch count as changed, of {moved['columns'].min()} to "
        f"{moved['columns'].max()} with enough values. Every batch would warn.",
        "",
        "## Results, as they become known",
        "",
        f"Newest parts with {MIN_FAILURES} known failures. A warning needs the whole 95% interval "
        f"beyond {MARGIN} times too many or too few.",
        "",
        md_table(replay),
    ]
    (RESULTS / "monitoring_check.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Week 8.3: the final test. Runs once, as written in docs/final_evaluation_protocol.md.

Four versions of the XGBoost model score the locked test period: trained once or again at every
batch, each with and without the four columns of station L3_S38. The protocol holds the method, the
numbers to report and what may be concluded; it was approved before the run.

Usage:
    uv run python scripts/experiments/final_test.py            # rehearsal on the valid split
    uv run python scripts/experiments/final_test.py --final    # the locked test, once

The rehearsal runs the same code one split earlier (train before, valid as the period to score) and
writes docs/results/final_test_rehearsal.md. The final run writes docs/results/final_test.md and
stops if that file exists, if the protocol is not approved or if the code changed since. Each takes
about 20 minutes. Every fitted model is saved, so a stopped run goes on where it was.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import CONFIG, COST_FP
from src.features.featurize import encode_categories
from src.features.tables import (
    CATEGORICAL,
    category_value_counts,
    counts_with_flag,
    fit_category_codes,
    keep_part_sql,
    kept_columns,
    load_features,
    load_ids,
)
from src.manifest import TRAINING_FILES, check, code_state, sha256_json
from src.model import registry
from src.model import working_model as wm
from src.model.calibration import reliability_table, theory_threshold
from src.my_dirs import DOCS, MODELS, PARQUET, RESULTS
from src.research import final_run as fr
from src.research.fold_models import SCORES, WORKERS, alert_scores
from src.research.neighbours import copy_flags
from src.research.reporting import md_table
from src.splits import TEST, VALID, load_timeline

PROTOCOL = DOCS / "final_evaluation_protocol.md"
REPORTS = {VALID: RESULTS / "final_test_rehearsal.md", TEST: RESULTS / "final_test.md"}
ONCE, OFTEN = "trained once", "retrained at every batch"
WITHOUT = ", without S38"
VERSIONS = (ONCE, OFTEN, ONCE + WITHOUT, OFTEN + WITHOUT)
PAIRS = {
    "retraining": (OFTEN, ONCE),
    "retraining, both without S38": (OFTEN + WITHOUT, ONCE + WITHOUT),
    "leaving out S38, trained once": (ONCE + WITHOUT, ONCE),
    "leaving out S38, retrained": (OFTEN + WITHOUT, OFTEN),
}
RATIOS = (20, 50, 100)
W = {}  # what each worker process keeps in memory


def load_worker(name: str) -> None:
    tl = load_timeline()
    period = fr.make_period(tl, name)
    ids, cnt = period.parts.Id.to_numpy(), counts_with_flag()
    keep = keep_part_sql(wm.POOL_PCT, "n")
    where = f"{keep} or s.split = '{name}'"
    x, y, _ = load_features(where, kept_columns(), cnt, ids)
    x_ids = load_ids(where, ids)
    names = wm.category_candidates(tl)
    codes = pq.read_table(CATEGORICAL, columns=["Id", *names]).to_pandas().set_index("Id")
    W.update(
        period=period, x=x, y=y, names=names, codes=codes.loc[x_ids],
        at=pd.Index(ids).get_indexer(x_ids), sampled=np.isin(x_ids, load_ids(keep, ids)),
    )  # fmt: skip


def one_model(job: tuple[bool, int, Path]) -> str:
    """Fit on what is known when batch ``i`` starts. The first model scores the whole period."""
    no_s38, i, out = job
    period, x, at = W["period"], W["x"], W["at"]
    known = period.known(i)
    ids = period.parts.Id.to_numpy()[known]
    levels = fit_category_codes(category_value_counts(ids, columns=W["names"]))
    encoded = encode_categories(W["codes"], levels)
    columns = [c for c in x if not (no_s38 and "L3_S38" in c)]
    rows = W["sampled"] & known[at]
    model = wm.fit(
        pd.concat([x.loc[rows, columns], encoded[rows]], axis=1).reset_index(drop=True),
        W["y"][rows],
    )
    batch = period.batch[at]
    score = np.flatnonzero(batch >= 0 if i == 0 else batch == i)
    p = model.predict(pd.concat([x[columns].iloc[score], encoded.iloc[score]], axis=1))
    part = out.with_suffix(".part.npz")
    np.savez(part, p=p, known=[known.sum(), W["y"][rows].sum(), len(columns) + len(levels)])
    part.replace(out)  # so that a stopped run leaves no half file
    return out.stem


def saved_model(name: str) -> np.ndarray:
    """Scores of the model file in use, built from the same columns."""
    bundle = registry.load_usable(MODELS, name)
    encoded = encode_categories(W["codes"], bundle.spec.category_levels)
    score = np.flatnonzero(W["period"].batch[W["at"]] >= 0)
    x = pd.concat([W["x"].iloc[score], encoded.iloc[score]], axis=1)
    return bundle.model.predict(x)


def fit_all(name: str, folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scores of every version per part of the period, and what each model was fitted on."""
    period = fr.make_period(load_timeline(), name)
    here = period.batch >= 0
    batch, n = period.batch[here], len(period.now)
    folder.mkdir(parents=True, exist_ok=True)
    jobs = {(s, i): folder / f"{'no_s38' if s else 'all'}_{i:02}.npz"
            for s in (False, True) for i in range(n)}  # fmt: skip
    todo = [(*k, f) for k, f in jobs.items() if not f.exists()]
    print(f"{len(jobs) - len(todo)} of {len(jobs)} models are already done", flush=True)
    df = period.parts[here].reset_index(drop=True)
    df["batch"] = batch
    with ProcessPoolExecutor(WORKERS, initializer=load_worker, initargs=(name,)) as workers:
        for k, done in enumerate(workers.map(one_model, todo)):
            print(f"{k + 1} of {len(todo)}: {done}", flush=True)
        if name == TEST:  # a rehearsal cannot use it: it was trained on the valid split
            df["saved model"] = workers.submit(
                saved_model, registry.read(MODELS)["current"]
            ).result()
    fitted = []
    for s, suffix in ((False, ""), (True, WITHOUT)):
        first = np.load(jobs[s, 0])["p"]
        latest = first.copy()
        for i in range(n):
            f = np.load(jobs[s, i])
            if i:
                latest[batch == i] = f["p"]
            if not s:
                parts, failures, columns = f["known"]
                fitted.append({"known": parts, "known failures": failures, "columns": columns})
        df[ONCE + suffix], df[OFTEN + suffix] = first, latest
    return df, pd.DataFrame(fitted)


def show(v: dict[str, float]) -> dict[str, str]:
    return {
        "PR-AUC": f"{v['pr_auc']:.4f}",
        "recall at 1%": f"{v['recall_1']:.3f}",
        "recall at 3%": f"{v['recall_3']:.3f}",
        "MCC": f"{v['mcc']:.3f}",
        "caught": f"{v['caught']:,}",
        "false alarms": f"{v['false']:,}",
        "cost vs nothing": f"{v['cost']:.1%}",
    }


def compare_with(name: str, y: np.ndarray, p: np.ndarray, alert: np.ndarray) -> dict:
    return {
        "period and model": name,
        "parts": f"{len(y):,}",
        "failures": f"{y.sum():,}",
        "failure rate": f"{y.mean():.3%}",
        **show(fr.numbers(y, p, alert)),
    }


def group_rows(df: pd.DataFrame, alert: dict[str, np.ndarray]) -> list[dict]:
    """Failures caught and false alarms per group of parts, for the two main versions."""
    cnt = counts_with_flag().loc[df.Id]
    route, s24 = (cnt.route_flag == 1).to_numpy(), (cnt.cnt_L1_S24 > 0).to_numpy()
    y = df.Response.to_numpy()
    rows = []
    for label, g in {
        "special route (S32 without S33)": route,
        "elsewhere, measured at S24": ~route & s24,
        "all other parts": ~route & ~s24,
    }.items():
        row = {"group": label, "parts": f"{g.sum():,}", "failures": f"{y[g].sum():,}"}
        for v in (ONCE, OFTEN):
            caught, false, *_ = fr.outcomes(y[g], alert[v][g])
            row |= {f"caught, {v}": f"{caught:,}", f"false alarms, {v}": f"{false:,}"}
        rows.append(row)
    return rows


def write_report(name: str, df: pd.DataFrame, fitted: pd.DataFrame, commit: str) -> None:
    period = fr.make_period(load_timeline(), name)
    y, t = df.Response.to_numpy(), df.t_max.to_numpy()
    score = {v: df[v].to_numpy() for v in VERSIONS}
    moved = {v: fr.shifted(period, p) for v, p in score.items()}
    alert = {v: p >= fr.CUT for v, p in moved.items()}
    models = {v: (score[v], alert[v]) for v in VERSIONS}
    boots = [fr.resamples(y, models, t, kind) for kind in ("parts", "periods")]

    results, claims = [], {}
    for v in VERSIONS:
        value = fr.numbers(y, score[v], alert[v])
        row = {"version": v, **show(value)}
        for k, label, form in (("pr_auc", "PR-AUC", ".4f"), ("mcc", "MCC", ".3f"),
                               ("cost", "cost vs nothing", ".1%")):  # fmt: skip
            low, high = fr.wider([b[v, k] for b in boots])
            row[label] += f" ({low:{form}} to {high:{form}})"
            claims[v, k] = (low, high)
        results.append(row)
    differences = []
    for label, (a, b) in PAIRS.items():
        row = {"effect of": label}
        for k, title, form in (("pr_auc", "PR-AUC", "+.4f"), ("cost", "cost vs nothing", "+.1%")):
            va, vb = (fr.with_interval(y, *models[v])[k] for v in (a, b))
            low, high = fr.wider([x[a, k] - x[b, k] for x in boots])
            row[title] = f"{va - vb:{form}} ({low:{form}} to {high:{form}})"
            claims[label, k] = (low, high)
        differences.append(row)

    def verdict(holds: bool) -> str:
        return "yes" if holds else "no"

    answers = [
        {"question": "1. Does the model rank better than chance?",
         "rule": "PR-AUC of the model trained once: interval above the failure rate",
         "answer": verdict(claims[ONCE, "pr_auc"][0] > y.mean())},
        {"question": "2. Do its alerts save money at our assumed costs?",
         "rule": "cost of the model trained once: interval below 100%",
         "answer": verdict(claims[ONCE, "cost"][1] < 1)},
        {"question": "3. Does retraining help?",
         "rule": "difference in cost: interval below 0",
         "answer": verdict(claims["retraining", "cost"][1] < 0)},
        {"question": "4. Does the ranking depend on the S38 columns?",
         "rule": "difference in PR-AUC without them, trained once: interval below 0",
         "answer": verdict(claims["leaving out S38, trained once", "pr_auc"][1] < 0)},
    ]  # fmt: skip

    folds = pd.read_parquet(PARQUET / SCORES)
    earlier = [
        compare_with("four blocks of the folds, trained once per block", folds.Response.to_numpy(),
                     folds.p.to_numpy(), alert_scores(folds).to_numpy() >= fr.CUT)
    ]  # fmt: skip
    if name == TEST:
        old = pd.read_parquet(PARQUET / f"final_{VALID}_scores.parquet")
        before = fr.make_period(load_timeline(), VALID)
        for v in (ONCE, OFTEN):
            p = old[v].to_numpy()
            earlier.append(compare_with(f"rehearsal on valid, {v}", old.Response.to_numpy(), p,
                                        fr.shifted(before, p) >= fr.CUT))  # fmt: skip
    earlier += [compare_with(f"**this period, {v}**", y, *models[v]) for v in (ONCE, OFTEN)]

    first = ~copy_flags(period.parts).is_repeat.to_numpy()[period.batch >= 0]
    groups = {"all records": np.ones(len(y), bool), "first records only": first}
    records = [
        {"records": g, "n": f"{r.sum():,}", "failures": f"{y[r].sum():,}", "version": v,
         **show(fr.numbers(y[r], score[v][r], alert[v][r]))}
        for g, r in groups.items() for v in (ONCE, OFTEN)
    ]  # fmt: skip
    ratios = []
    for ratio in RATIOS:
        miss = COST_FP * ratio
        cut = theory_threshold(COST_FP, miss)
        row = {"cost ratio": f"1:{ratio}", "alert from": f"{cut:.2%}"}
        for v in (ONCE, OFTEN):
            caught, false, *_ = fr.outcomes(y, moved[v] >= cut)
            cost = fr.relative_cost(y, moved[v] >= cut, COST_FP, miss)
            row[v] = f"{cost:.1%} ({caught:,} caught, {false:,} false alarms)"
        ratios.append(row)
    rel = reliability_table(y, score[ONCE], moved[ONCE])
    calibration = pd.DataFrame(
        {"parts": rel.n.map("{:,}".format), "mean probability": rel.pred.map("{:.2%}".format),
         "failure rate": rel.obs.map("{:.2%}".format)}
    )  # fmt: skip
    batches = []
    for i, f in fitted.iterrows():
        r = (df.batch == i).to_numpy()
        batches.append(
            {"batch": i + 1, "final checks": f"{t[r].min():.0f} to {t[r].max():.0f}",
             "parts": f"{r.sum():,}", "failures": y[r].sum(), "failure rate": f"{y[r].mean():.2%}",
             "failures known at its start": f"{f['known failures']:,}",
             **{f"caught, {v}": (alert[v][r] & (y[r] == 1)).sum() for v in (ONCE, OFTEN)},
             **{f"false alarms, {v}": (alert[v][r] & (y[r] == 0)).sum() for v in (ONCE, OFTEN)}}
        )  # fmt: skip
    unused = int((~period.known(0) & (period.batch < 0)).sum())
    title = (
        "# The final test of the XGBoost model (week 8.3)"
        if name == TEST
        else "# Rehearsal of the final test, on the valid split (week 8.3)"
    )
    note = (
        "This is the one run of [the protocol](../final_evaluation_protocol.md) on the locked test "
        "period. Older models were scored on this period in weeks 2 to 4, so it was not unseen, "
        "but nothing in this model was chosen with it after 20 December 2026."
        if name == TEST
        else "**Not a test result.** The settings of the model were chosen on parts that include "
        "this period. It shows that the script works and gives numbers to compare with. The test "
        "split was not read."
    )
    text = [
        title, "",
        f"Generated by `scripts/experiments/final_test.py` at commit `{commit[:7]}`. {note}", "",
        f"{len(y):,} parts in {len(period.now)} batches by final check, {y.sum():,} failures, "
        f"failure rate {y.mean():.3%}. The first model was fitted on {fitted.known[0]:,} earlier "
        f"parts with {fitted['known failures'][0]:,} failures and {fitted['columns'][0]} columns; "
        f"{unused:,} earlier parts had no known result yet and were left out. Label delay "
        f"{period.delay:.2f}.", "",
        "## Results", "",
        "In brackets: 95% intervals, the wider one of resampling parts and resampling 20 whole "
        "periods. Cost: 10 per false alarm, 500 per miss, against flagging nothing.", "",
        md_table(pd.DataFrame(results)), "",
        "## Differences", "", md_table(pd.DataFrame(differences)), "",
        "## The four questions of the protocol", "", md_table(pd.DataFrame(answers)), "",
        "## Next to the earlier estimates", "",
        "The failure rates differ, so PR-AUC cannot be compared directly.", "",
        md_table(pd.DataFrame(earlier)), "",
        "## Without repeat records", "", md_table(pd.DataFrame(records)), "",
        "## By group of parts", "", md_table(pd.DataFrame(group_rows(df, alert))), "",
        "## Other cost ratios", "", md_table(pd.DataFrame(ratios)), "",
        "## Calibration of the model trained once", "",
        "After the shift to the recent failure rate, from the lowest to the highest scores. Mean "
        f"probability before the shift {score[ONCE].mean():.3%}, after it "
        f"{moved[ONCE].mean():.3%}, failure rate {y.mean():.3%}.", "",
        md_table(calibration), "",
        "## Batch by batch", "", md_table(pd.DataFrame(batches)),
    ]  # fmt: skip
    if name == TEST:
        p = df["saved model"].to_numpy()
        text += [
            "", "## The model file in use", "",
            f"`{registry.read(MODELS)['current']}` was also trained on the {unused:,} parts "
            f"without a known result. PR-AUC {fr.average_precision(y, p):.4f}, rank correlation "
            f"with the model trained once {pd.Series(p).corr(df[ONCE], method='spearman'):.3f}.",
        ]  # fmt: skip
    REPORTS[name].write_text("\n".join(text) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(prog="python final_test.py", description=__doc__.splitlines()[0])
    ap.add_argument("--final", action="store_true", help="score the locked test period, once")
    name = TEST if ap.parse_args().final else VALID
    code = code_state()
    if code["dirty"]:
        raise SystemExit("uncommitted changes: commit them first")
    if name == TEST:
        if REPORTS[TEST].exists():
            raise SystemExit(f"{REPORTS[TEST].name} exists: the final test has been run")
        fr.check_lock(PROTOCOL)
    check(TRAINING_FILES)
    key = f"{sha256_json(CONFIG)[:8]}_{code['commit'][:7]}"
    df, fitted = fit_all(name, PARQUET / f"final_{name}_{key}")
    df.to_parquet(PARQUET / f"final_{name}_scores.parquet", index=False)
    write_report(name, df, fitted, code["commit"])
    print(f"wrote {REPORTS[name]}")


if __name__ == "__main__":
    main()

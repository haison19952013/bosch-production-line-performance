"""Week 7.3: which columns and stations does the XGBoost model rely on, and is that stable?

The XGBoost model (767 columns, three seeds) is fitted on each rolling fold and measured on the
later evaluation block, one process per fold:

- built-in gain: ``gain`` is the average per split (the scikit-learn default of XGBoost),
  ``total_gain`` its sum over the splits; both on the training parts, as shares of the total
- permutation: drop in PR-AUC on the block when a column is shuffled (mean of 3 shuffles, all three
  seed models averaged as in the XGBoost model)
- SHAP: mean absolute contribution to the log-odds over the block (XGBoost ``pred_contribs``); for a
  station the contributions of its columns are added per part first
- station permutation: all columns of a station shuffled together
- removal: the XGBoost model refitted without a group of columns, which shows what other columns can
  replace

Rules, written before the first run:

- a column survives if it is in the top 20 of all four folds
- overlap between folds is read against the overlap between the single seeds of one fold, which is
  the part caused by the random sampling of the fit and not by time
- a station stands out if, in all four blocks, it is in the top 10 by station permutation with a
  positive drop and in the top 10 by station SHAP (the route flag and the total count belong to no
  single station: they are shown but not ranked)
- nothing here changes the XGBoost model; the feature set was closed in 7.1

Added after the first runs, so descriptive only: the refits without L1_S24, L3_S38 and L3_S29 with
L3_S30 (measures that disagree), the main reason of the flagged parts per block, and the table of
the flagged route.

Run again in week 8.1 for the new settings of the XGBoost model, with the same method and rules.

The training windows are nested, so the folds are not independent and the overlap is an upper
estimate. Importance describes the model, not the causes of failures. Test split never read.

Writes docs/results/importance_stability.md.

Usage: uv run python scripts/experiments/importance_stability.py   (about 6 minutes)
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import COST_FN, COST_FP
from src.features.stations import FLAG_GROUP, TOTAL_GROUP, column_group
from src.features.tables import CATEGORICAL, counts_with_flag
from src.metrics import average_precision
from src.model import working_model as wm
from src.model.calibration import theory_threshold
from src.my_dirs import PARQUET, RESULTS
from src.research import fold_data as fd
from src.research import fold_models as fm
from src.research.importance import TreeEvaluator, mean_overlap, permutation_drop, survivors, top
from src.research.reporting import md_table

SEEDS, REPEATS, TOP_COLUMNS, TOP_STATIONS = wm.SEEDS, 3, 20, 10
ROUTE = "L3_S32, L3_S33 and route flag"
FAMILIES = ("flag", "count", "categorical", "raw")
LINES = ("L0", "L1", "L2", "L3")
REMOVED = {  # label -> stations (or the flag) that the XGBoost model is refitted without
    FLAG_GROUP: (FLAG_GROUP,),
    "L3_S32": ("L3_S32",),
    ROUTE: ("L3_S32", "L3_S33", FLAG_GROUP),
    "L1_S24": ("L1_S24",),
    "L3_S38": ("L3_S38",),
    "L3_S29 and L3_S30": ("L3_S29", "L3_S30"),
}
VISITS = (FLAG_GROUP, "L3_S32", "L3_S33", "L3_S38", "L1_S24", "L3_S29", "L3_S30")
MEASURES = {
    "gain": "gain (average per split)",
    "total_gain": "total gain",
    "shap": "SHAP",
    "perm": "permutation",
}
SHAP_CHUNK = 20_000


def as_matrix(b: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """float32 matrix (categories as codes, NaN for missing) and the XGBoost feature types."""
    x = np.empty(b.shape, dtype="float32")
    types = []
    for j, c in enumerate(b.columns):
        if isinstance(b[c].dtype, pd.CategoricalDtype):
            codes = b[c].cat.codes.to_numpy()
            x[:, j] = np.where(codes < 0, np.nan, codes)
            types.append("c")
        else:
            x[:, j] = b[c].to_numpy("float32")
            types.append("q")
    return x, types


def shap_summary(boosters, x, types, columns, groups, flagged) -> dict:
    """SHAP summaries over the block, computed in chunks of parts."""
    p = len(columns)
    member = np.zeros((p, len(groups)), dtype="float32")
    for i, cols in enumerate(groups.values()):
        member[cols, i] = 1
    col_abs, seed_abs = np.zeros(p), np.zeros((len(boosters), p))
    station_abs, margins, reasons = np.zeros(len(groups)), [], []
    for start in range(0, len(x), SHAP_CHUNK):
        dm = xgb.DMatrix(
            x[start : start + SHAP_CHUNK],
            feature_names=columns,
            feature_types=types,
            nthread=wm.PARAMS["n_jobs"],
        )
        parts = [b.predict(dm, pred_contribs=True) for b in boosters]
        margins.append(np.stack([c.sum(axis=1) for c in parts]))
        for s, c in enumerate(parts):
            seed_abs[s] += np.abs(c[:, :p]).sum(axis=0)
        mean = np.mean(parts, axis=0)[:, :p]
        col_abs += np.abs(mean).sum(axis=0)
        by_station = mean @ member
        station_abs += np.abs(by_station).sum(axis=0)
        reasons.append(by_station[flagged[start : start + SHAP_CHUNK]])
    return {
        "column": col_abs / len(x),
        "seed": seed_abs / len(x),
        "station": station_abs / len(x),
        "margins": np.concatenate(margins, axis=1),
        "flagged": np.concatenate(reasons),  # flagged parts by station
    }


def shuffle_groups(columns: list[str]) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    """Column positions per station, and per larger group (route columns, families, lines)."""
    stations: dict[str, list[int]] = {}
    for j, c in enumerate(columns):
        stations.setdefault(column_group(c)[0], []).append(j)
    larger = {name: sum((stations[m] for m in REMOVED[name]), []) for name in REMOVED}
    larger = {name: cols for name, cols in larger.items() if len(REMOVED[name]) > 1}
    for f in FAMILIES:
        larger[f"all {f} columns"] = [j for j, c in enumerate(columns) if column_group(c)[1] == f]
    for line in LINES:  # the route flag is built from two L3 stations
        extra = stations[FLAG_GROUP] if line == "L3" else []
        larger[f"line {line}"] = extra + [
            j for s, cols in stations.items() if s.startswith(line) for j in cols
        ]
    return stations, larger


def measure_fold(k: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Column importances, group importances, reasons of the flagged parts and checks of a fold."""
    d = fd.load_fold(k)
    a, b = fd.matrices(d)
    y, columns = d.y_eval, list(b.columns)
    model = wm.fit(a, d.y_train)
    boosters = [m.get_booster() for m in model.models]
    x, types = as_matrix(b)
    dm = xgb.DMatrix(x, feature_names=columns, feature_types=types, nthread=wm.PARAMS["n_jobs"])
    margins = [m.predict(dm, output_margin=True).astype("float64") for m in boosters]
    prob = model.predict(b)
    saved = pd.read_parquet(PARQUET / fm.SCORES)
    saved = saved[saved.fold == k + 1]
    flagged = saved.p_alert.to_numpy() >= theory_threshold(COST_FP, COST_FN)

    cols = pd.DataFrame(index=pd.Index(columns, name="column"))
    for kind in ("gain", "total_gain"):
        shares = [pd.Series(m.get_score(importance_type=kind), dtype="float64") for m in boosters]
        shares = [(s / s.sum()).reindex(columns).fillna(0) for s in shares]
        for s, v in zip(SEEDS, shares, strict=True):
            cols[f"{kind}_seed{s}"] = v
        cols[kind] = np.mean(shares, axis=0)

    stations, larger = shuffle_groups(columns)
    shap = shap_summary(boosters, x, types, columns, stations, flagged)
    cols["shap"] = shap["column"]
    by_column = np.asfortranarray(x)  # one copy shared by the evaluators
    evaluators = [TreeEvaluator(m, by_column) for m in boosters]
    single = {c: [j] for j, c in enumerate(columns)}
    drops = permutation_drop(evaluators, margins, y, single, REPEATS)
    cols["perm"] = drops["drop"]
    for i, s in enumerate(SEEDS):
        cols[f"shap_seed{s}"] = shap["seed"][i]
        cols[f"perm_seed{s}"] = drops[f"model_{i}"]

    drops = permutation_drop(evaluators, margins, y, {**stations, **larger}, REPEATS)
    station = pd.DataFrame({"perm": drops["drop"]})
    station["shap"] = pd.Series(shap["station"], index=list(stations))

    order = np.argsort(-shap["flagged"], axis=1)[:, :3]
    names = np.array(list(stations), dtype=object)[order]
    names[np.take_along_axis(shap["flagged"], order, axis=1) <= 0] = ""  # does not raise the score
    reasons = pd.DataFrame(names, columns=["first", "second", "third"])
    reasons["Response"] = y[flagged]

    refits = {}
    for name, members in REMOVED.items():
        out = [c for c in columns if column_group(c)[0] in members]
        p = wm.fit(a.drop(columns=out), d.y_train).predict(b.drop(columns=out))
        refits[name] = average_precision(y, p)

    checks = {
        "score": float(np.abs(saved.p.to_numpy() - prob).max()),
        "shap": float(np.abs(shap["margins"] - margins).max()),
        "pr_auc": average_precision(y, prob),
        "n": len(prob),
        "refits": refits,
    }
    fold = k + 1
    return cols.assign(fold=fold), station.assign(fold=fold), reasons.assign(fold=fold), checks


def visit_rates(stations: list[str]) -> pd.DataFrame:
    """Failure rate of parts with and without a measurement at each station, per block."""
    scores = pd.read_parquet(PARQUET / fm.SCORES)
    cnt = counts_with_flag().loc[scores.Id]
    y, fold = scores.Response.to_numpy(), scores.fold.to_numpy()
    rows = []
    for s in stations:
        seen = (cnt["route_flag"] if s == FLAG_GROUP else cnt[f"cnt_{s}"]).to_numpy() > 0
        per = [f"{y[seen & (fold == f)].mean():.2%}" for f in range(1, 5)]
        rows.append(
            {
                "station": s,
                "share of parts": f"{seen.mean():.1%}",
                "share of failures": f"{seen[y == 1].mean():.1%}",
                "failure rate with": f"{y[seen].mean():.2%}",
                "failure rate without": f"{y[~seen].mean():.2%}",
                "rate with, per block": ", ".join(per),
            }
        )
    return pd.DataFrame(rows)


def route_table() -> pd.DataFrame:
    """Failure rate on the flagged route by the ``L3_S32_F3854`` code and a visit to L3_S38."""
    scores = pd.read_parquet(PARQUET / fm.SCORES)
    cnt = counts_with_flag().loc[scores.Id]
    code = pd.read_parquet(CATEGORICAL, columns=["Id", "L3_S32_F3854"]).set_index("Id")
    df = scores.assign(
        code=np.where(code.L3_S32_F3854.loc[scores.Id].isin(["T2", "T4"]), "T2 or T4", "other"),
        s38=np.where(cnt.cnt_L3_S38 > 0, "yes", "no"),
    )[cnt.route_flag.to_numpy() == 1]
    rows = []
    for (s38, c), g in df.groupby(["s38", "code"]):
        per = [g.Response[g.fold == f] for f in range(1, 5)]
        rows.append(
            {
                "measured at L3_S38": s38,
                "code of L3_S32_F3854": c,
                "parts": f"{len(g):,}",
                "failures": int(g.Response.sum()),
                "failure rate": f"{g.Response.mean():.1%}",
                "per block: parts (failed)": ", ".join(f"{len(v)} ({v.mean():.0%})" for v in per),
            }
        )
    return pd.DataFrame(rows)


def reason_table(why: pd.DataFrame) -> pd.DataFrame:
    """Flagged parts by main reason, and how many of them failed in each block."""
    rows = []
    for s in why["first"].value_counts().index:
        g = why[why["first"] == s]
        per = [g.Response[g.fold == f] for f in range(1, 5)]
        in_top3 = why[["first", "second", "third"]].eq(s).any(axis=1).mean()
        rows.append(
            {
                "station": s,
                "parts with this main reason": f"{len(g):,} ({len(g) / len(why):.1%})",
                "of them failed": f"{g.Response.mean():.1%}",
                "per block: parts (failed)": ", ".join(
                    f"{len(v)} ({v.mean():.0%})" if len(v) else "0" for v in per
                ),
                "among the first three reasons": f"{in_top3:.1%}",
            }
        )
    return pd.DataFrame(rows)


def spread(v) -> str:
    """Values of the four blocks, in order."""
    return ", ".join(f"{x:.4f}" for x in v)


def stability_table(col: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """How much the top 20 columns agree between folds and between seeds, per measure."""
    rows, surviving = [], {}
    for m, label in MEASURES.items():
        wide = col[m].unstack("fold")
        tops = [top(wide[f], TOP_COLUMNS) for f in wide]
        surviving[label] = survivors(tops)
        by_seed = [
            mean_overlap([top(col.loc[f, f"{m}_seed{s}"], TOP_COLUMNS) for s in SEEDS])
            for f in range(1, 5)
        ]
        rows.append(
            {
                "measure": label,
                "in the top 20 of all 4 folds": f"{len(surviving[label])} of {TOP_COLUMNS}",
                "shared by two folds (mean)": f"{mean_overlap(tops):.1f}",
                "shared by two seeds of one fold (mean)": f"{np.mean(by_seed):.1f}",
                "distinct columns over the folds": len({c for t in tops for c in t}),
            }
        )
    return pd.DataFrame(rows), surviving


def column_table(col: pd.DataFrame) -> pd.DataFrame:
    """The top 10 columns of each measure with their rank by every measure."""
    mean = {m: col[m].groupby("column").mean() for m in MEASURES}
    rank = {m: v.rank(ascending=False, method="min").astype(int) for m, v in mean.items()}
    listed = sorted({c for m in MEASURES for c in top(mean[m], 10)}, key=lambda c: rank["perm"][c])
    perm = col.perm.unstack("fold")
    tops = [top(perm[f], TOP_COLUMNS) for f in perm]
    return pd.DataFrame(
        {
            "column": c,
            "station": column_group(c)[0],
            **{f"rank by {label}": rank[m][c] for m, label in MEASURES.items()},
            "PR-AUC drop per block": spread(perm.loc[c]),
            "folds in top 20 (permutation)": sum(c in t for t in tops),
        }
        for c in listed
    )


def main() -> None:
    with ProcessPoolExecutor(fm.WORKERS) as pool:
        cols, stations, reasons, checks = zip(*pool.map(measure_fold, range(4)), strict=True)
    col = pd.concat(cols).reset_index().set_index(["fold", "column"])
    st = pd.concat(stations).rename_axis("group").reset_index().set_index(["fold", "group"])
    why = pd.concat(reasons, ignore_index=True)
    refits = pd.DataFrame([c["refits"] for c in checks]).T
    base = np.array([c["pr_auc"] for c in checks])

    perm = st.perm.unstack("fold")
    shap = st.shap.unstack("fold").dropna()  # the larger groups have no SHAP value
    not_stations = [FLAG_GROUP, TOTAL_GROUP]
    ranked = shap.index.drop(not_stations)
    top_perm = [top(perm.loc[ranked, f], TOP_STATIONS) for f in perm]
    top_shap = [top(shap.loc[ranked, f], TOP_STATIONS) for f in shap]
    order = perm.loc[ranked].mean(axis=1).sort_values(ascending=False).index.tolist()
    stand_out = [s for s in order if s in survivors(top_perm) and s in survivors(top_shap)]

    stability, surviving = stability_table(col)
    shown = dict.fromkeys(
        [*order[:10], *top(shap.loc[ranked].mean(axis=1), TOP_STATIONS), *not_stations]
    )
    station_rows = [
        {
            "station": s,
            "PR-AUC drop (mean)": f"{perm.loc[s].mean():.4f}",
            "per block": spread(perm.loc[s]),
            "mean abs SHAP (mean)": f"{shap.loc[s].mean():.3f}",
            "blocks in top 10: permutation, SHAP": "not ranked"
            if s in not_stations
            else f"{sum(s in t for t in top_perm)}, {sum(s in t for t in top_shap)}",
            "stands out": "**yes**" if s in stand_out else "",
        }
        for s in shown
    ]
    larger = perm.drop(shap.index).mean(axis=1).sort_values(ascending=False).index
    larger_rows = [
        {
            "group": g,
            "PR-AUC drop (mean)": f"{perm.loc[g].mean():.4f}",
            "per block": spread(perm.loc[g]),
        }
        for g in larger
    ]
    refit_rows = [
        {
            "removed": g,
            "columns": sum(column_group(c)[0] in REMOVED[g] for c in col.loc[1].index),
            "drop when shuffled (mean)": f"{perm.loc[g].mean():.4f}",
            "drop when removed and refitted (mean)": f"{(base - refits.loc[g]).mean():.4f}",
            "refitted, per block": spread(base - refits.loc[g]),
        }
        for g in REMOVED
    ]
    text = [
        "# Importance and stability of the XGBoost model (week 7.3, model of week 8.1)",
        "",
        "Generated by `scripts/experiments/importance_stability.py`; its docstring holds the "
        "definitions and the rules, written before the first run. Rolling folds, test not read; "
        f"{sum(c['n'] for c in checks):,} parts. PR-AUC of the XGBoost model per block: "
        f"{spread(base)} "
        f'(mean {base.mean():.4f}). Values "per block" are blocks 1 to 4 in time order. '
        "Importance describes what the model uses, not what causes failures.",
        "",
        f"Checks: largest difference to the saved scores {max(c['score'] for c in checks):.1e}; "
        "largest difference between the SHAP sum and the log-odds "
        f"{max(c['shap'] for c in checks):.1e}.",
        "",
        "## Stability of the top 20 columns",
        "",
        md_table(stability),
        "",
        "The training windows are nested, so the overlap between folds is an upper estimate. The "
        "seed comparison uses single models (and one shuffle for permutation), so it is noisier "
        "than the fold comparison, which averages three.",
        "",
        *[f"- Survive by {m}: {', '.join(s) or 'none'}" for m, s in surviving.items()],
        "",
        "## Columns: the top 10 of each measure side by side",
        "",
        md_table(column_table(col)),
        "",
        "## Stations: all columns of a station together",
        "",
        md_table(pd.DataFrame(station_rows)),
        "",
        f"Top 10 lists shared by two folds: {mean_overlap(top_perm):.1f} by permutation, "
        f"{mean_overlap(top_shap):.1f} by SHAP. Stations in the top 10 of all four blocks: "
        f"{', '.join(survivors(top_perm)) or 'none'} (permutation); "
        f"{', '.join(survivors(top_shap)) or 'none'} (SHAP).",
        "",
        "## Main reason of the flagged parts",
        "",
        f"For each of the {len(why):,} parts that the alert rule of the XGBoost model flags: the "
        "station with "
        "the largest positive SHAP sum.",
        "",
        md_table(reason_table(why)),
        "",
        "## Larger groups shuffled together",
        "",
        md_table(pd.DataFrame(larger_rows)),
        "",
        "## Shuffled against removed and refitted",
        "",
        md_table(pd.DataFrame(refit_rows)),
        "",
        "A large drop when shuffled with a small drop when removed means that other columns carry "
        "the same information.",
        "",
        "## Failure rates of parts with and without a measurement at the station",
        "",
        md_table(visit_rates(list(dict.fromkeys([*stand_out, *VISITS])))),
        "",
        "## Inside the flagged route",
        "",
        "Parts with a measurement at L3_S32 and none at L3_S33, in the evaluation blocks.",
        "",
        md_table(route_table()),
    ]
    (RESULTS / "importance_stability.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

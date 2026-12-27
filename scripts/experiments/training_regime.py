"""Week 7.1: how to train the XGBoost model, judged on the rolling time-ordered folds.

A. Grid: 10% or all of the passes; default XGBoost (depth 6, learning rate 0.3, 100 trees), 200
   trees at learning rate 0.05, or early stopping at learning rate 0.05 (at most 600 trees,
   patience 50, PR-AUC on the latest 15% of the fold's training parts, unsampled, then a refit on
   all of the fold's training parts with the tree count found); depth 3, 4 and 6 for the last two.
B. The honest route failure rate (src/encoding.py) added to the XGBoost model under the setting
   chosen in A.
C. Why week 4 saw "more passes is worse": the same comparison with the 702 raw columns.

Rules, written before the results were seen:
- Setting: among the settings whose pooled PR-AUC is within one standard error of the best (the
  paired-bootstrap standard error of the difference to the best), take the one with the least
  work (training rows x trees x depth, the early-stopping fit included).
- Route failure rate: added to the XGBoost model only if it passes the keep rule (pooled interval
  above 0, not worse in at least 3 of 4 blocks) AND pooled recall at 3% alerts does not fall.

Test split never read. Three seeds averaged, odds-corrected. Folds run in parallel, 5 threads
each. Writes docs/results/training_regime.md.

Usage: uv run python scripts/experiments/training_regime.py   (several minutes)
"""

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from src.features.tables import (
    category_value_counts,
    counts_with_flag,
    fit_category_codes,
    keep_part_sql,
    kept_columns,
    load_ids,
)
from src.metrics import recall_at_rate
from src.my_dirs import PARQUET, RESULTS
from src.research.bootstrap import boot_ap, interval
from src.research.fold_data import load_fold_data
from src.research.fold_models import score_seeds
from src.research.reporting import md_table, summary
from src.research.route_encoding import route_failure_rate
from src.splits import assert_no_test, inner_time_split, load_timeline, rolling_folds

SEEDS = (0, 1, 2)
THREADS = 5
MIN_COUNT = 100
MAX_TREES, PATIENCE = 600, 50
SETTINGS = {"default": {"n_estimators": 100, "learning_rate": 0.3, "max_depth": 6}}
SETTINGS |= {
    f"200 trees, depth {d}": {"n_estimators": 200, "learning_rate": 0.05, "max_depth": d}
    for d in (3, 4, 6)
}
SETTINGS |= {
    f"early stopping, depth {d}": {"early": True, "learning_rate": 0.05, "max_depth": d}
    for d in (3, 4, 6)
}


def stopped_trees(x, y, fit_rows, stop_rows, seed: int, params: dict) -> int:
    """Tree count with the best PR-AUC on the later slice."""
    yf = y[fit_rows]
    m = XGBClassifier(
        n_estimators=MAX_TREES,
        early_stopping_rounds=PATIENCE,
        eval_metric="aucpr",
        random_state=seed,
        scale_pos_weight=float((len(yf) - yf.sum()) / yf.sum()),
        subsample=0.8,
        colsample_bytree=0.8,
        enable_categorical=True,
        n_jobs=THREADS,
        **params,
    )
    m.fit(x.iloc[fit_rows], yf, eval_set=[(x.iloc[stop_rows], y[stop_rows])], verbose=False)
    return int(m.best_iteration) + 1


def prepare(k: int):
    """Timeline, fold ``k`` and the candidate categorical columns (first fold's window only)."""
    tl = load_timeline()
    folds = rolling_folds(tl)
    ids, labels = tl.Id.to_numpy(), tl.split.to_numpy()
    assert_no_test(labels[folds[k].train])
    assert_no_test(labels[folds[k].evaluate])
    cand = list(fit_category_codes(category_value_counts(ids[folds[0].train]), MIN_COUNT))
    return tl, folds[k], ids, cand


def frames(d) -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.concat([d.x_train, d.cat_train], axis=1), pd.concat([d.x_eval, d.cat_eval], axis=1)


def run_grid(k: int) -> dict:
    """Scores of every setting on block ``k``, tree counts and work."""
    tl, fold, ids, cand = prepare(k)
    d = load_fold_data(fold, ids, [], counts_with_flag(), cand, MIN_COUNT, pass_pct=100)
    x, x_eval = frames(d)
    y = d.y_train
    t = tl.set_index("Id").loc[d.ids_train]
    fit_rows, stop_rows = inner_time_split(t.t_min, t.t_max, fold.delay)
    in_sample = np.isin(d.ids_train, load_ids(keep_part_sql(10, "n"), ids[fold.train]))
    out = {"y": d.y_eval, "scores": {}, "trees": {}, "work": {}, "seconds": {}}
    for pct in (10, 100):
        rows = np.flatnonzero(in_sample) if pct == 10 else np.arange(len(y))
        xa, ya = x.iloc[rows].reset_index(drop=True), y[rows]
        ratio = float((len(ya) - ya.sum()) / ya.sum())
        inner = np.intersect1d(rows, fit_rows)
        for name, setting in SETTINGS.items():
            t0, p = time.time(), dict(setting)
            if p.pop("early", False):
                trees = [stopped_trees(x, y, inner, stop_rows, s, p) for s in SEEDS]
                parts = [
                    score_seeds(
                        xa, ya, x_eval, ratio, pct, (s,), n_estimators=n, n_jobs=THREADS, **p
                    )
                    for s, n in zip(SEEDS, trees, strict=True)
                ]
                score = np.mean(parts, axis=0)
                fitted = sum(min(n + PATIENCE, MAX_TREES) for n in trees) * len(inner)
            else:
                trees = [p["n_estimators"]] * len(SEEDS)
                score = score_seeds(xa, ya, x_eval, ratio, pct, SEEDS, n_jobs=THREADS, **p)
                fitted = 0
            key = (pct, name)
            out["scores"][key], out["trees"][key] = score, trees
            out["work"][key] = (fitted + sum(trees) * len(ya)) * p["max_depth"]
            out["seconds"][key] = time.time() - t0
    return out


def run_encoding(args) -> tuple[np.ndarray, np.ndarray]:
    """The model and the model plus the route failure rate on block ``k`` under the chosen
    setting."""
    k, pct, setting, trees = args
    tl, fold, ids, cand = prepare(k)
    d = load_fold_data(fold, ids, [], counts_with_flag(), cand, MIN_COUNT, pass_pct=pct)
    a, b = frames(d)
    pool = tl.set_index("Id")
    y = pool.Response.where(pool.split.isin(["train", "valid"]), 0)
    path = pd.read_parquet(PARQUET / "path_features.parquet", columns=["Id", "path_code"])
    path = path.set_index("Id").path_code.reindex(pool.index)
    tr = ids[fold.train]
    p = {n: v for n, v in setting.items() if n != "early"} | {"n_jobs": THREADS}
    a2 = a.assign(route_rate=route_failure_rate(path, y, tr, d.ids_train, own=True))
    b2 = b.assign(route_rate=route_failure_rate(path, y, tr, d.ids_eval, own=False))
    return tuple(
        np.mean(
            [
                score_seeds(
                    u, d.y_train, v, d.scale_pos_weight, pct, (s,), **(p | {"n_estimators": n})
                )
                for s, n in zip(SEEDS, trees, strict=True)
            ],
            axis=0,
        )
        for u, v in ((a, b), (a2, b2))
    )


def run_raw(k: int, pct: int) -> dict:
    """Flag, counts and 702 raw columns (week 4's features), default XGBoost, one seed."""
    _, fold, ids, _ = prepare(k)
    cols = kept_columns()
    d = load_fold_data(fold, ids, cols, counts_with_flag(), [], MIN_COUNT, pass_pct=pct)
    res = {"y": d.y_eval}
    for name, c in (("raw", list(d.x_train.columns)), ("base", None)):
        c = c or [v for v in d.x_train.columns if v not in set(cols)]
        res[name] = score_seeds(
            d.x_train[c], d.y_train, d.x_eval[c], d.scale_pos_weight, pct, (0,), n_jobs=20
        )
    return res


def main() -> None:
    t0 = time.time()
    with ProcessPoolExecutor(4) as pool:
        grid = list(pool.map(run_grid, range(4)))
        print(f"grid done ({time.time() - t0:.0f}s)", flush=True)
        blocks = [g["y"] for g in grid]
        y = np.concatenate(blocks)
        keys = list(grid[0]["scores"])
        scores = {k: np.concatenate([g["scores"][k] for g in grid]) for k in keys}
        ap = {k: average_precision_score(y, scores[k]) for k in keys}
        work = {k: sum(g["work"][k] for g in grid) for k in keys}
        best = max(ap, key=ap.get)
        boot = boot_ap(pool, y, scores)
        se = {k: float(np.std(boot[best] - boot[k], ddof=1)) for k in keys}
        eligible = [k for k in keys if ap[best] - ap[k] <= se[k]]
        chosen = min(eligible, key=work.get)
        print(f"best {best}, chosen {chosen} ({time.time() - t0:.0f}s)", flush=True)

        setting = SETTINGS[chosen[1]]
        jobs = [(k, chosen[0], setting, grid[k]["trees"][chosen]) for k in range(4)]
        enc = list(pool.map(run_encoding, jobs))
        pair = {
            "XGBoost model": np.concatenate([e[0] for e in enc]),
            "XGBoost model + route failure rate": np.concatenate([e[1] for e in enc]),
        }
        b = boot_ap(pool, y, pair)
        print(f"encoding done ({time.time() - t0:.0f}s)", flush=True)

    s, c = pair.values()
    lo, hi = interval(b["XGBoost model + route failure rate"] - b["XGBoost model"])
    diff = average_precision_score(y, c) - average_precision_score(y, s)
    not_worse = sum(
        average_precision_score(g, e[1]) >= average_precision_score(g, e[0])
        for g, e in zip(blocks, enc, strict=True)
    )
    recall_ok = recall_at_rate(y, c, 0.03) >= recall_at_rate(y, s, 0.03)
    keep = lo > 0 and not_worse >= 3 and recall_ok

    # C runs one fold at a time: all passes with 702 raw columns take several GB
    raw = {pct: [run_raw(k, pct) for k in range(4)] for pct in (10, 100)}
    print(f"raw done ({time.time() - t0:.0f}s)", flush=True)

    grid_rows = [
        {
            "passes": f"{k[0]}%",
            "setting": k[1],
            **summary(y, blocks, scores[k]),
            "gap to best (1 SE)": f"{ap[best] - ap[k]:.4f} ({se[k]:.4f})",
            "work vs chosen": f"{work[k] / work[chosen]:.1f}x",
            "status": "**chosen**" if k == chosen else ("within 1 SE" if k in eligible else ""),
        }
        for k in keys
    ]
    tree_rows = [
        {
            "passes": f"{k[0]}%",
            "setting": k[1],
            **{f"fold {i + 1}": ", ".join(map(str, g["trees"][k])) for i, g in enumerate(grid)},
        }
        for k in keys
        if k[1].startswith("early")
    ]
    raw_rows = [
        {
            "features": label,
            "passes": f"{pct}%",
            **summary(y, blocks, np.concatenate([r[name] for r in raw[pct]])),
        }
        for name, label in (("base", "flag + counts"), ("raw", "flag + counts + 702 raw"))
        for pct in (10, 100)
    ]
    text = [
        "# Training regime of the XGBoost model (week 7.1)",
        "",
        "Generated by `scripts/experiments/training_regime.py`; its docstring holds the choice "
        "rules, written before the run. Rolling folds over train and valid parts (test not "
        f"read): {len(y):,} evaluation parts, {int(y.sum()):,} failures, prevalence "
        f"{y.mean():.3%}. Three seeds averaged, odds-corrected before pooling. Compare rows "
        "within a table; blocks differ in prevalence.",
        "",
        "## A. Share of passes, depth and early stopping",
        "",
        md_table(pd.DataFrame(grid_rows)),
        "",
        f"Best pooled PR-AUC: {best[0]}% of passes, {best[1]}. Chosen (least work within one "
        f"standard error of the best): **{chosen[0]}% of passes, {chosen[1]}**. The standard "
        "error is that of the paired difference to the best over 200 resamples of the parts. "
        "Work = training rows x trees x depth. A calibrated model has a mean prediction equal "
        "to the prevalence.",
        "",
        "Trees found by early stopping (three seeds):",
        "",
        md_table(pd.DataFrame(tree_rows)),
        "",
        "## B. The route failure rate as a feature, under the chosen setting",
        "",
        md_table(pd.DataFrame([{"features": n, **summary(y, blocks, v)} for n, v in pair.items()])),
        "",
        f"Difference {diff:+.4f} (95% interval {lo:+.4f} to {hi:+.4f}), not worse in {not_worse} "
        f"of 4 blocks, recall at 3% alerts {'does not fall' if recall_ok else 'falls'}. "
        "Decision by the rule: "
        f"**{'added to the XGBoost model' if keep else 'not added to the XGBoost model'}**.",
        "",
        "## C. More passes, with and without the 702 raw columns",
        "",
        md_table(pd.DataFrame(raw_rows)),
        "",
        "Default XGBoost with subsample and colsample 0.8, one seed, no categorical columns.",
    ]
    (RESULTS / "training_regime.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print(f"written ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

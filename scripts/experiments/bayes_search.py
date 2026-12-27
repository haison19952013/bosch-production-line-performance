"""Week 8.1b: does a Bayesian search find better settings than those of the XGBoost model?

``BayesSearchCV`` (scikit-optimize) over a pipeline of ``RandomUnderSampler`` (imbalanced-learn) and
XGBoost, on the columns of the XGBoost model. The folds are the four rolling time-ordered ones: the
sampler touches the training rows only and every evaluation block stays unsampled. The search tries
40 settings with one seed each (12 random, then proposed by a Gaussian process) and maximizes the
mean PR-AUC of the blocks. Searched together: the class mix (failures per pass, 0.03 to 1), the
failure weight, number of trees, learning rate, depth, minimum child weight, row and column share,
L2 penalty.

The XGBoost model here is the one of week 7; the result became the new XGBoost model
(``src.model.working_model``).

Rule, written before the run: the best setting is refitted with three seeds, averaged and
odds-corrected like the XGBoost model. It replaces the setting of the XGBoost model only if the
paired-bootstrap interval of the pooled PR-AUC difference is above 0, PR-AUC is not worse in at
least 3 of 4 blocks and recall at 3% alerts does not fall.

The same blocks choose and judge the setting, which flatters it. So a second, stricter check: take
the setting that is best on blocks 1 and 2 only and compare it with the XGBoost model on blocks 3
and 4.

Added after the result: the same difference with whole time periods resampled (roadmap, section 3,
rule 6), because failures come in bursts.

Passes for the sampler come from a fixed 30% of them (hash of ``Id``) to limit memory. Category
levels are fitted on the first fold's training window. Test split never read. Writes
docs/results/bayes_search.md and data/parquet/bayes_search_{trials,scores}.parquet.

Usage: uv run python scripts/experiments/bayes_search.py
Add "report" to rewrite the report from the saved files.
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score
from sklearn.model_selection import cross_val_score
from skopt.space import Integer, Real

from src.features.tables import (
    category_value_counts,
    counts_with_flag,
    fit_category_codes,
    keep_part_sql,
    kept_columns,
    load_category_codes,
    load_features,
    load_ids,
)
from src.model.calibration import odds_correction
from src.my_dirs import PARQUET, RESULTS
from src.research.bootstrap import boot_ap, time_block_interval
from src.research.fold_models import WEEK7_PARAMS, WEEK7_SCORES, WORKERS
from src.research.reporting import md_table, summary
from src.research.tuning import RatioXGB, bayes_search
from src.splits import assert_no_test, load_timeline, rolling_folds

N_ITER, N_INITIAL, SEEDS, POOL_PCT = 40, 12, (0, 1, 2), 30
SPACE = {
    "sample__sampling_strategy": Real(0.03, 1.0, prior="log-uniform"),
    "model__weight_power": Real(0.0, 1.0),
    "model__n_estimators": Integer(50, 600, prior="log-uniform"),
    "model__learning_rate": Real(0.01, 0.2, prior="log-uniform"),
    "model__max_depth": Integer(1, 6),
    "model__min_child_weight": Real(1.0, 100.0, prior="log-uniform"),
    "model__subsample": Real(0.5, 1.0),
    "model__colsample_bytree": Real(0.3, 1.0),
    "model__reg_lambda": Real(0.1, 100.0, prior="log-uniform"),
}
# The XGBoost model in the same harness; 10% of the passes is 0.064 to 0.076 failures per pass
OLD_SETTING = {
    "sample__sampling_strategy": 0.07,
    "model__weight_power": 1.0,
    **{f"model__{k}": v for k, v in WEEK7_PARAMS.items() if k != "n_jobs"},
    "model__subsample": 0.8,
    "model__colsample_bytree": 0.8,
}
TRIALS = PARQUET / "bayes_search_trials.parquet"
SCORES = PARQUET / "bayes_search_scores.parquet"
MATRIX = PARQUET / "bayes_search_matrix.npy"  # read by the worker processes without copies


def build() -> tuple[np.ndarray, np.ndarray, np.ndarray, list, list, list[int]]:
    """Labels, Ids, fold numbers of the rows, folds as rows, column types and passes per fold."""
    tl = load_timeline()
    folds = rolling_folds(tl)
    ids, labels = tl.Id.to_numpy(), tl.split.to_numpy()
    for f in folds:
        assert_no_test(labels[f.train])
        assert_no_test(labels[f.evaluate])
    levels = fit_category_codes(category_value_counts(ids[folds[0].train]))
    pool = load_ids(keep_part_sql(POOL_PCT, "n"), ids[folds[-1].train])
    used = np.union1d(pool, np.concatenate([ids[f.evaluate] for f in folds]))
    x, y, _ = load_features("true", kept_columns(), counts_with_flag(), used)
    cats = load_category_codes(used, levels)
    matrix = np.lib.format.open_memmap(
        MATRIX, mode="w+", dtype="float32", shape=(len(x), x.shape[1] + cats.shape[1])
    )
    matrix[:, : x.shape[1]] = x.to_numpy("float32")
    for j, c in enumerate(cats):
        codes = cats[c].cat.codes.to_numpy()
        matrix[:, x.shape[1] + j] = np.where(codes < 0, np.nan, codes)
    matrix.flush()
    in_pool = np.isin(used, pool)
    cv = [
        (
            np.flatnonzero(in_pool & np.isin(used, ids[f.train])),
            np.flatnonzero(np.isin(used, ids[f.evaluate])),
        )
        for f in folds
    ]
    response = tl.Response.to_numpy()
    n_passes = [int((response[f.train] == 0).sum()) for f in folds]
    types = ["q"] * x.shape[1] + ["c"] * cats.shape[1]
    return y, used, cv, types, n_passes


def pipeline(types: list[str], seed: int, setting: dict | None = None) -> Pipeline:
    pipe = Pipeline(
        [
            ("sample", RandomUnderSampler(random_state=seed)),
            (
                "model",
                RatioXGB(
                    feature_types=types,
                    enable_categorical=True,
                    random_state=seed,
                    n_jobs=WEEK7_PARAMS["n_jobs"],
                ),
            ),
        ]
    )
    return pipe.set_params(**(setting or {}))


def fit_and_score(types, seed, setting, train, evaluate, y) -> tuple[np.ndarray, float]:
    """Raw scores of one fold and seed, and how much sampling and weight inflate the odds."""
    x = np.load(MATRIX, mmap_mode="r")
    pipe = pipeline(types, seed, setting).fit(x[train], y[train])
    kept = pipe["sample"].sample_indices_
    passes = int((y[train][kept] == 0).sum())
    return pipe.predict_proba(x[evaluate])[:, 1], pipe["model"].scale_pos_weight / passes


def final_scores(types, setting, cv, y, n_passes) -> np.ndarray:
    """Three seeds averaged, then odds-corrected, for the evaluation rows of all folds in order."""
    jobs = [(k, s) for k in range(len(cv)) for s in SEEDS]
    res = Parallel(n_jobs=WORKERS)(
        delayed(fit_and_score)(types, s, setting, *cv[k], y) for k, s in jobs
    )
    out = []
    for k in range(len(cv)):
        mine = [r for r, (f, _) in zip(res, jobs, strict=True) if f == k]
        inflation = float(np.mean([r[1] for r in mine])) * n_passes[k]
        out.append(odds_correction(np.mean([r[0] for r in mine], axis=0), 1.0, inflation))
    return np.concatenate(out)


def compute() -> tuple[pd.DataFrame, pd.DataFrame]:
    t0 = time.time()
    y, used, cv, types, n_passes = build()
    x = np.load(MATRIX, mmap_mode="r")
    print(f"data {x.shape} ({time.time() - t0:.0f}s)", flush=True)
    base = cross_val_score(
        pipeline(types, 0, OLD_SETTING), x, y, cv=cv, scoring="average_precision", n_jobs=WORKERS
    )
    print(
        f"the XGBoost model in this harness {base.round(4)} ({time.time() - t0:.0f}s)", flush=True
    )
    search = bayes_search(pipeline(types, 0), SPACE, cv, N_ITER, N_INITIAL, n_jobs=WORKERS)
    search.fit(
        x,
        y,
        callback=lambda r: print(
            f"trial {len(r.func_vals)}: {-r.func_vals[-1]:.4f}, best {-min(r.func_vals):.4f} "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        ),
    )
    res = search.cv_results_
    trials = pd.DataFrame([dict(p) for p in res["params"]])
    for k in range(4):
        trials[f"block {k + 1}"] = res[f"split{k}_test_score"]
    trials["seconds"] = res["mean_fit_time"]
    trials.insert(0, "trial", [str(i + 1) for i in range(len(trials))])
    row = {
        "trial": "XGBoost model",
        **OLD_SETTING,
        **{f"block {k + 1}": v for k, v in enumerate(base)},
    }
    trials = pd.concat([trials, pd.DataFrame([row])], ignore_index=True)
    rows = np.concatenate([e for _, e in cv])
    scores = pd.DataFrame(
        {
            "Id": used[rows],
            "fold": np.repeat(range(1, 5), [len(e) for _, e in cv]),
            "Response": y[rows],
            "tuned": final_scores(types, dict(search.best_params_), cv, y, n_passes),
        }
    )
    print(f"done ({time.time() - t0:.0f}s)", flush=True)
    return trials, scores


def main() -> None:
    if "report" in sys.argv[1:]:
        trials, df = pd.read_parquet(TRIALS), pd.read_parquet(SCORES)
        trials = trials.replace({"trial": {"S": "XGBoost model"}})  # its name before week 7.6
    else:
        trials, df = compute()
        trials.to_parquet(TRIALS, index=False)
        df.to_parquet(SCORES, index=False)
    saved = pd.read_parquet(PARQUET / WEEK7_SCORES).set_index("Id").p
    df["XGBoost model"] = saved.loc[df.Id].to_numpy()
    y = df.Response.to_numpy()
    blocks = [g for _, g in df.groupby("fold")]
    labels = [g.Response.to_numpy() for g in blocks]
    with ProcessPoolExecutor(8) as pool:
        boot = boot_ap(pool, y, {n: df[n].to_numpy() for n in ("XGBoost model", "tuned")})
    low, high = np.quantile(boot["tuned"] - boot["XGBoost model"], [0.025, 0.975])
    diff = average_precision_score(y, df.tuned) - average_precision_score(y, df["XGBoost model"])
    not_worse = sum(
        average_precision_score(g.Response, g.tuned)
        >= average_precision_score(g.Response, g["XGBoost model"])
        for g in blocks
    )
    rows = {n: summary(y, labels, df[n].to_numpy()) for n in ("XGBoost model", "tuned")}
    start = load_timeline().set_index("Id").t_min.loc[df.Id].to_numpy()
    periods = []
    for name, first, n_blocks in (("all blocks", 1, 20), ("blocks 3 and 4", 3, 10)):
        m = (df.fold >= first).to_numpy()
        a, b = df.tuned.to_numpy()[m], df["XGBoost model"].to_numpy()[m]
        lo, hi = time_block_interval(y[m], a, b, start[m], n_blocks)
        gain = average_precision_score(y[m], a) - average_precision_score(y[m], b)
        periods.append(f"{name} {gain:+.4f} ({lo:+.4f} to {hi:+.4f}, {n_blocks} periods)")
    recall_ok = float(rows["tuned"]["recall@3%"]) >= float(rows["XGBoost model"]["recall@3%"])
    better = low > 0 and not_worse >= 3 and recall_ok

    names = [f"block {k}" for k in range(1, 5)]
    trials["mean"] = trials[names].mean(axis=1)
    tried, s_row = (
        trials[trials.trial != "XGBoost model"],
        trials[trials.trial == "XGBoost model"].iloc[0],
    )
    early = tried.loc[tried[names[:2]].mean(axis=1).idxmax()]
    best = tried.loc[tried["mean"].idxmax()]
    show = pd.concat([tried.nlargest(8, "mean"), trials[trials.trial == "XGBoost model"]])
    table = pd.DataFrame({"trial": show.trial})
    for c in SPACE:
        values = show[c].astype(float)
        table[c.split("__")[1]] = [
            "default" if np.isnan(v) else f"{v:.0f}" if v >= 10 else f"{v:.3g}" for v in values
        ]
    for c in (*names, "mean"):
        table[c] = show[c].map("{:.4f}".format)
    random_best = tried["mean"].iloc[:N_INITIAL].max()
    text = [
        "# Bayesian search over sampling and model settings (week 8.1b)",
        "",
        "Generated by `scripts/experiments/bayes_search.py`; its docstring holds the search space "
        "and the rule, written before the run. Rolling folds, evaluation blocks never resampled, "
        f"test not read; {len(df):,} parts, {y.sum():,} failures, prevalence {y.mean():.3%}.",
        "",
        "## Best settings (one seed)",
        "",
        md_table(table),
        "",
        f"{len(tried)} settings tried. Best mean of the first {N_INITIAL} (random) "
        f"{random_best:.4f}, of all {best['mean']:.4f}, the XGBoost model {s_row['mean']:.4f}. "
        "`sampling_strategy` is failures per pass after under-sampling.",
        "",
        "## Best setting against the XGBoost model (three seeds)",
        "",
        md_table(pd.DataFrame([{"model": n, **r} for n, r in rows.items()])),
        "",
        f"Difference {diff:+.4f} pooled PR-AUC (95% interval {low:+.4f} to {high:+.4f}), not "
        f"worse in {not_worse} of 4 blocks, recall at 3% alerts "
        f"{'does not fall' if recall_ok else 'falls'}. By the rule: "
        f"**{'replaces' if better else 'does not replace'} the setting of the XGBoost model**.",
        "",
        f"With whole time periods resampled instead of single parts: {'; '.join(periods)}. This is "
        "the wider and more honest interval, because failures come in bursts.",
        "",
        "## Stricter check: choose on blocks 1 and 2, judge on blocks 3 and 4 (one seed)",
        "",
        md_table(
            pd.DataFrame(
                {
                    "setting": label,
                    **{n: f"{r[n]:.4f}" for n in names},
                    "mean of blocks 3 and 4": f"{r[names[2:]].mean():.4f}",
                }
                for label, r in (
                    ("XGBoost model", s_row),
                    (f"trial {early.trial}, best on 1 and 2", early),
                )
            )
        ),
    ]
    (RESULTS / "bayes_search.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

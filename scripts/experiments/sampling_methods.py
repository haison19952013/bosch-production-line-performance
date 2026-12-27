"""Week 8.1a: which way of handling the class imbalance suits the XGBoost model?

About 0.6% of the parts fail. All methods use the columns and tree settings of the XGBoost model
(200 trees, learning rate 0.05, depth 3), are fitted on each rolling fold's training parts and
scored on the whole, unsampled evaluation block. Scores are averaged over the models of a method and
odds-corrected for its pass share and failure weight. Methods:

- current: a fixed 10% of the passes (hash of ``Id``) with ``scale_pos_weight`` = pass:failure ratio
- RandomUnderSampler: 3%, 10% or 30% of the passes, or one pass per failure, drawn again for every
  model, with full, square-root or no weight; also 10 models instead of 3
- all passes, with and without weight
- RandomOverSampler: failures repeated until they equal the passes
- SMOTENC: synthetic failures until they equal the passes. It rejects missing cells, so they are
  filled first (median, category "missing"); the same filled data with a weight is the control
- SMOTE adapted to missing cells (``src.research.smote.smote_missing``), which needs no filling

The samplers are those of imbalanced-learn.

The XGBoost model here is the one of week 7 (10% of the passes, full weight).

Rule, written before the run. The current method is 10% of the passes with full weight. A method
replaces it only if the paired-bootstrap interval of the pooled PR-AUC difference is above 0, PR-AUC
is not worse in at least 3 of 4 blocks, and recall at 3% alerts does not fall. If several pass: the
least training work among those within one standard error of the best of them. With 17
candidates one can pass by luck, so a small gain needs a second look.

Test split never read. Writes docs/results/sampling_methods.md and
data/parquet/sampling_scores.parquet.

Usage: uv run python scripts/experiments/sampling_methods.py
Add "report" to rewrite the report from the saved scores.
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import average_precision_score

from src.features.tables import (
    SAMPLE_PASS_PCT,
    category_value_counts,
    counts_with_flag,
    fit_category_codes,
    keep_part_sql,
    kept_columns,
    load_ids,
)
from src.model.calibration import odds_correction
from src.model.working_model import undersample
from src.my_dirs import PARQUET, RESULTS
from src.research.bootstrap import boot_ap
from src.research.fold_data import load_fold_data
from src.research.fold_models import WEEK7_PARAMS, WEEK7_SCORES, WORKERS, fit_seeds
from src.research.reporting import md_table, summary
from src.research.smote import fill_missing, smote_missing, smotenc
from src.splits import assert_no_test, load_timeline, rolling_folds

SCORES = PARQUET / "sampling_scores.parquet"
INFO = PARQUET / "sampling_info.parquet"


@dataclass(frozen=True)
class Method:
    """``passes`` in percent (0 = as many as failures), ``weight`` as a power of the ratio."""

    passes: int
    weight: float = 1.0
    models: int = 3
    fixed: bool = False  # the hashed 10% sample of the XGBoost model for every model
    extra: str = ""  # "copies", "smotenc", "filled" or "smote"


CURRENT = "current: fixed 10% of passes, full weight"
LIGHT = {
    CURRENT: Method(10, fixed=True),
    "current with 10 models": Method(10, models=10, fixed=True),
    "under-sampling to 10%, full weight": Method(10),
    "under-sampling to 10%, full weight, 10 models": Method(10, models=10),
    "under-sampling to 10%, square-root weight": Method(10, 0.5),
    "under-sampling to 10%, no weight": Method(10, 0.0),
    "under-sampling to 3%, full weight": Method(3),
    "under-sampling to 3%, no weight": Method(3, 0.0),
    "under-sampling to 30%, full weight": Method(30),
    "under-sampling to 30%, no weight": Method(30, 0.0),
    "under-sampling to 1:1": Method(0),
    "under-sampling to 1:1, 10 models": Method(0, models=10),
    "over-sampling to 1:1 (on the 10% sample)": Method(10, 0.0, fixed=True, extra="copies"),
    "SMOTENC to 1:1 (10% sample, cells filled)": Method(10, 0.0, fixed=True, extra="smotenc"),
    "full weight (10% sample, cells filled)": Method(10, fixed=True, extra="filled"),
    "SMOTE for missing cells to 1:1 (10% sample)": Method(10, 0.0, fixed=True, extra="smote"),
}
HEAVY = {
    "all passes, full weight": Method(100),
    "all passes, no weight": Method(100, 0.0),
}
METHODS = LIGHT | HEAVY


def run_method(m: Method, x, y, in_sample, x_eval, n_passes: int) -> tuple[np.ndarray, int]:
    """Corrected mean probability on the block, and the training rows over all models.

    ``in_sample`` marks the rows of the working sample, ``n_passes`` is the number of passes
    before any sampling.
    """
    raw, inflation, rows_used = [], [], 0
    n_fail = int(y.sum())
    for s in range(m.models):
        if m.fixed:
            xa, ya = x[in_sample].reset_index(drop=True), y[in_sample]
        elif m.passes == 100:
            xa, ya = x, y
        else:
            keep = round(n_passes * m.passes / 100) if m.passes else n_fail
            xa, ya = undersample(x, y, min(keep, int((y == 0).sum())), s)
        share = m.passes / 100 if m.passes else n_fail / n_passes
        xe = x_eval
        if m.extra in ("smotenc", "filled"):
            xa, xe = fill_missing(xa, x_eval)
        if m.extra == "copies":
            xa, ya = RandomOverSampler(random_state=s).fit_resample(xa, ya)
        elif m.extra == "smotenc":
            xa, ya = smotenc(xa, ya, s)
        elif m.extra == "smote":
            n_new = int((ya == 0).sum() - n_fail)
            new = smote_missing(xa[ya == 1].reset_index(drop=True), n_new, s)
            xa = pd.concat([xa, new.astype(xa.dtypes.to_dict())], ignore_index=True)
            ya = np.concatenate([ya, np.ones(n_new, dtype=ya.dtype)])
        weight = float((len(ya) - ya.sum()) / ya.sum()) ** m.weight
        model = fit_seeds(xa, ya, weight, (s,), **WEEK7_PARAMS)[0]
        raw.append(model.predict_proba(xe)[:, 1])
        inflation.append(weight * ya.sum() / n_fail / share)
        rows_used += len(ya)
    # averaged before the correction, as in src.research.fold_models.score_seeds
    return odds_correction(np.mean(raw, axis=0), 1.0, float(np.mean(inflation))), rows_used


def run_fold(args) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scores and work of the light (30% of passes loaded) or heavy (all passes) methods."""
    k, heavy = args
    tl = load_timeline()
    folds = rolling_folds(tl)
    ids, labels = tl.Id.to_numpy(), tl.split.to_numpy()
    assert_no_test(labels[folds[k].train])
    assert_no_test(labels[folds[k].evaluate])
    cand = list(fit_category_codes(category_value_counts(ids[folds[0].train])))
    d = load_fold_data(
        folds[k], ids, kept_columns(), counts_with_flag(), cand, pass_pct=100 if heavy else 30
    )
    x = pd.concat([d.x_train, d.cat_train], axis=1)
    x_eval = pd.concat([d.x_eval, d.cat_eval], axis=1)
    y = d.y_train
    in_sample = np.isin(d.ids_train, load_ids(keep_part_sql(SAMPLE_PASS_PCT, "n"), d.ids_train))
    n_passes = int(len(folds[k].train) - y.sum())
    out = pd.DataFrame({"Id": d.ids_eval, "fold": k + 1, "Response": d.y_eval})
    info = []
    for name, m in (HEAVY if heavy else LIGHT).items():
        t0 = time.time()
        out[name], rows = run_method(m, x, y, in_sample, x_eval, n_passes)
        info.append({"method": name, "fold": k + 1, "rows": rows, "seconds": time.time() - t0})
        print(f"fold {k + 1}: {name} ({time.time() - t0:.0f}s)", flush=True)
    return out, pd.DataFrame(info)


def compute() -> tuple[pd.DataFrame, pd.DataFrame]:
    with ProcessPoolExecutor(WORKERS) as pool:
        light = list(pool.map(run_fold, [(k, False) for k in range(4)]))
    with ProcessPoolExecutor(WORKERS) as pool:  # all passes take several GB per fold
        heavy = list(pool.map(run_fold, [(k, True) for k in (3, 0, 2, 1)]))
    a = pd.concat([o for o, _ in light], ignore_index=True)
    b = pd.concat([o for o, _ in heavy], ignore_index=True).drop(columns=["fold", "Response"])
    return a.merge(b, on="Id"), pd.concat([i for _, i in light + heavy], ignore_index=True)


def main() -> None:
    if "report" in sys.argv[1:]:
        df, info = pd.read_parquet(SCORES), pd.read_parquet(INFO)
    else:
        df, info = compute()
        df.to_parquet(SCORES, index=False)
        info.to_parquet(INFO, index=False)
    y = df.Response.to_numpy()
    blocks = [g for _, g in df.groupby("fold")]
    labels = [g.Response.to_numpy() for g in blocks]
    with ProcessPoolExecutor(8) as pool:
        boot = boot_ap(pool, y, {n: df[n].to_numpy() for n in METHODS})
    work = info.groupby("method").rows.sum()
    ap = {n: average_precision_score(y, df[n]) for n in METHODS}
    rows, passed = {}, []
    base = summary(y, labels, df[CURRENT].to_numpy())
    for n in METHODS:
        s = summary(y, labels, df[n].to_numpy())
        low, high = np.quantile(boot[n] - boot[CURRENT], [0.025, 0.975])
        not_worse = sum(
            average_precision_score(g.Response, g[n])
            >= average_precision_score(g.Response, g[CURRENT])
            for g in blocks
        )
        ok = low > 0 and not_worse >= 3 and float(s["recall@3%"]) >= float(base["recall@3%"])
        if ok and n != CURRENT:
            passed.append(n)
        rows[n] = {
            "method": n,
            **s,
            "difference to current (95% interval)": ""
            if n == CURRENT
            else f"{ap[n] - ap[CURRENT]:+.4f} ({low:+.4f} to {high:+.4f})",
            "blocks not worse": "" if n == CURRENT else f"{not_worse} of 4",
            "training rows": f"{work[n] / work[CURRENT]:.1f}x",
            "passes the rule": "yes" if n in passed else "",
        }
    chosen = CURRENT
    if passed:
        best = max(passed, key=ap.get)
        near = [n for n in passed if ap[best] - ap[n] <= np.std(boot[best] - boot[n], ddof=1)]
        chosen = min(near, key=work.get)
    saved = pd.read_parquet(PARQUET / WEEK7_SCORES).set_index("Id").p
    gap = float(np.abs(saved.loc[df.Id].to_numpy() - df[CURRENT]).max())
    order = sorted(METHODS, key=ap.get, reverse=True)
    text = [
        "# Handling the class imbalance (week 8.1a)",
        "",
        "Generated by `scripts/experiments/sampling_methods.py`; its docstring holds the methods "
        f"and the rule, written before the run. Rolling folds, test not read; {len(df):,} "
        f"evaluation parts, never resampled, {y.sum():,} failures, prevalence {y.mean():.3%}. "
        "Columns and tree settings of the XGBoost model for every method.",
        "",
        md_table(pd.DataFrame([rows[n] for n in order])),
        "",
        f"Chosen by the rule: **{chosen}**.",
        "",
        '"Full weight" is `scale_pos_weight` = pass:failure ratio of the training rows. A '
        "calibrated method has a mean prediction close to the prevalence. Largest difference "
        f"between the current method here and the saved scores of the XGBoost model: {gap:.1e}.",
    ]
    (RESULTS / "sampling_methods.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

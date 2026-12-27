"""Week 7.1 submission: the retuned XGBoost model on the unlabelled Kaggle test parts (provisional).

The XGBoost model = route flag, 51 route counts, 13 categorical columns and the 702 raw columns; 10%
of passes, 200 trees, learning rate 0.05, depth 3, three seeds averaged, odds-corrected
(training_regime.py, raw_columns_retest.py). Fitted on the train and valid parts only, so our own
test split stays unread. `kaggle_submission.py` keeps the week 6 files.

  submission_S71_rule.csv   flagged when the corrected probability is at least 10/510 (cost rule)
  submission_S71_mcc.csv    flagged above the threshold with the best MCC on the rolling folds

With the argument `timing`, 109 timing columns are added: files `submission_S71_timing_*.csv` and
the report kaggle_submission_v2_timing.md. That version was rejected by the rule in
timing_retest.py; it is submitted only as an external check.

The report also gives the MCC expected on Kaggle, from four random folds of the train and valid
parts, because Kaggle's test parts are interleaved in time with the training parts. The Kaggle score
is an external check and never drives a model choice.

Writes data/submissions/*.csv (git-ignored) and docs/results/kaggle_submission_v2.md.

Usage: uv run python scripts/experiments/kaggle_submission_v2.py [timing]   (about 3 minutes)
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, matthews_corrcoef
from xgboost import XGBClassifier

from src.config import COST_FN, COST_FP
from src.features.featurize import add_route_flag
from src.features.tables import (
    SAMPLE_PASS_PCT,
    category_value_counts,
    counts_with_flag,
    fit_category_codes,
    keep_part_sql,
    kept_columns,
    load_category_codes,
    load_features,
    load_ids,
)
from src.metrics import best_mcc_threshold, cost_at
from src.model.calibration import odds_correction, theory_threshold
from src.my_dirs import DATA, PARQUET, RESULTS, raw_csv
from src.research.extra_features import load_timing
from src.research.fold_data import load_fold_data
from src.research.fold_models import score_seeds
from src.research.reporting import md_table
from src.splits import Fold, assert_no_test, load_timeline, rolling_folds

SEEDS = (0, 1, 2)
SETTING = {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3}
OUT = DATA / "submissions"


def pool_positions(tl: pd.DataFrame) -> np.ndarray:
    """Row positions of the train and valid parts that have a timestamp."""
    in_pool = tl.split.isin(["train", "valid"]) & tl.t_min.notna()
    return np.flatnonzero(in_pool.to_numpy())


def add_timing(x: pd.DataFrame, timing: pd.DataFrame, rows: np.ndarray) -> pd.DataFrame:
    return pd.concat([x, timing.loc[rows].reset_index(drop=True)], axis=1)


def fold_scores(args: tuple[str, int, bool]) -> tuple[np.ndarray, np.ndarray]:
    """Labels and scores of one rolling block or one random fold."""
    scheme, k, with_timing = args
    tl = load_timeline()
    folds = rolling_folds(tl)
    ids, labels = tl.Id.to_numpy(), tl.split.to_numpy()
    cand = list(fit_category_codes(category_value_counts(ids[folds[0].train])))
    fold = folds[k]
    if scheme == "random":
        pos = pool_positions(tl)
        part = np.random.default_rng(0).permutation(len(pos)) % 4
        fold = Fold(f"random {k + 1}", 0, 0, 0, pos[part != k], pos[part == k])
    assert_no_test(labels[fold.train])
    assert_no_test(labels[fold.evaluate])
    d = load_fold_data(fold, ids, kept_columns(), counts_with_flag(), cand)
    a = pd.concat([d.x_train, d.cat_train], axis=1)
    b = pd.concat([d.x_eval, d.cat_eval], axis=1)
    if with_timing:
        timing = load_timing()
        a, b = add_timing(a, timing, d.ids_train), add_timing(b, timing, d.ids_eval)
    return d.y_eval, score_seeds(a, d.y_train, b, d.scale_pos_weight, n_jobs=5, **SETTING)


def score_kaggle_parts(tl: pd.DataFrame, with_timing: bool) -> tuple[pd.Series, int]:
    """Corrected probability per Kaggle test part, and the number of parts available to fit on."""
    ids, labels = tl.Id.to_numpy(), tl.split.to_numpy()
    pos = pool_positions(tl)
    assert_no_test(labels[pos])
    fit_ids, cols = ids[pos], kept_columns()
    cand = list(fit_category_codes(category_value_counts(ids[rolling_folds(tl)[0].train])))
    levels = fit_category_codes(category_value_counts(fit_ids, columns=cand))
    keep = keep_part_sql(SAMPLE_PASS_PCT, "n")
    x, y, _ = load_features(keep, cols, counts_with_flag(), fit_ids)
    ids_fit = load_ids(keep, fit_ids)
    x = pd.concat([x, load_category_codes(ids_fit, levels)], axis=1)
    if with_timing:
        x = add_timing(x, load_timing(), ids_fit)
        test_timing = load_timing("test_")
    spw = float((len(y) - y.sum()) / y.sum())
    models = [
        XGBClassifier(
            random_state=s,
            scale_pos_weight=spw,
            subsample=0.8,
            colsample_bytree=0.8,
            enable_categorical=True,
            n_jobs=20,
            **SETTING,
        ).fit(x, y)
        for s in SEEDS
    ]

    counts = add_route_flag(
        pd.read_parquet(PARQUET / "test_station_counts.parquet").set_index("Id")
    )
    parts = []
    numeric = pq.ParquetFile(PARQUET / "test_numeric.parquet")
    for batch in numeric.iter_batches(batch_size=200_000, columns=["Id", *cols]):
        df = batch.to_pandas().sort_values("Id")  # load_category_codes returns Id order
        batch_ids = df.Id.to_numpy()
        cat = load_category_codes(batch_ids, levels, path=PARQUET / "test_categorical.parquet")
        xt = counts.loc[batch_ids].reset_index(drop=True)
        xt = xt.join(df[cols].astype("float32").reset_index(drop=True))
        xt = pd.concat([xt, cat], axis=1)
        if with_timing:
            xt = add_timing(xt, test_timing, batch_ids)
        assert list(xt.columns) == list(x.columns)
        raw = np.mean([m.predict_proba(xt)[:, 1] for m in models], axis=0)
        p = odds_correction(raw, SAMPLE_PASS_PCT / 100, spw)
        parts.append(pd.Series(p, index=batch_ids))
    return pd.concat(parts), len(fit_ids)


def main() -> None:
    t0 = time.time()
    with_timing = sys.argv[1:] == ["timing"]
    jobs = [(s, k, with_timing) for s in ("rolling", "random") for k in range(4)]
    with ProcessPoolExecutor(4) as pool:
        out = list(pool.map(fold_scores, jobs))
    y_roll, p_roll = (np.concatenate(v) for v in zip(*out[:4], strict=True))
    y_rand, p_rand = (np.concatenate(v) for v in zip(*out[4:], strict=True))
    thresholds = {
        "rule": theory_threshold(COST_FP, COST_FN),
        "mcc": best_mcc_threshold(y_roll, p_roll)[0],
    }
    print(f"folds done ({time.time() - t0:.0f}s)", flush=True)

    p, n_fit = score_kaggle_parts(load_timeline(), with_timing)
    sample = pd.read_csv(raw_csv("sample_submission"))
    assert p.index.is_unique and len(p) == len(sample)
    p = p.loc[sample.Id.to_numpy()]
    assert p.notna().all()
    print(f"Kaggle parts scored ({time.time() - t0:.0f}s)", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, thr in thresholds.items():
        file = f"submission_S71_{'timing_' if with_timing else ''}{name}.csv"
        sub = pd.DataFrame({"Id": sample.Id, "Response": (p.to_numpy() >= thr).astype("int8")})
        sub.to_csv(OUT / file, index=False)
        back = pd.read_csv(OUT / file)
        assert list(back.columns) == ["Id", "Response"] and back.Id.equals(sample.Id)
        assert set(back.Response.unique()) <= {0, 1}
        nothing = y_roll.sum() * COST_FN
        rows.append(
            {
                "file": file,
                "threshold": f"p >= {thr:.2%}",
                "flagged": f"{back.Response.sum():,} ({back.Response.mean():.3%})",
                "MCC, rolling folds": f"{matthews_corrcoef(y_roll, p_roll >= thr):.3f}",
                "MCC, random folds (expected on Kaggle)": (
                    f"{matthews_corrcoef(y_rand, p_rand >= thr):.3f}"
                ),
                "cost vs nothing, rolling": (
                    f"{cost_at(y_roll, p_roll, thr, COST_FP, COST_FN) / nothing:.1%}"
                ),
            }
        )
    what = "the 702 raw columns, 109 timing columns" if with_timing else "the 702 raw columns"
    report = "kaggle_submission_v2_timing.md" if with_timing else "kaggle_submission_v2.md"
    text = [
        "# Kaggle submission files after week 7.1 (provisional)",
        "",
        "Generated by `scripts/experiments/kaggle_submission_v2.py`. XGBoost model with "
        f"{what} and the 7.1 setting, "
        "fitted on the train and valid parts only "
        f"({n_fit:,} parts); our own test split was not read. {len(p):,} Kaggle parts.",
        "",
        md_table(pd.DataFrame(rows)),
        "",
        "PR-AUC: rolling folds "
        f"{average_precision_score(y_roll, p_roll):.4f}, random folds "
        f"{average_precision_score(y_rand, p_rand):.4f}. The MCC threshold comes from the "
        "rolling folds, so its rolling MCC is slightly optimistic. The Kaggle score is an "
        "external check and never drives a model choice.",
    ]
    (RESULTS / report).write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()

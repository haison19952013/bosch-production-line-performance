"""Week 8.1 submission: the tuned model S on the unlabelled Kaggle test parts (provisional).

S is `src.working_model`, fitted on the train and valid parts only, so our own test split stays
unread. `kaggle_submission_v2.py` keeps the files of week 7.1.

  submission_S81_rule.csv   flagged when the corrected probability is at least 10/510 (cost rule)
  submission_S81_mcc.csv    flagged above the threshold with the best MCC on the rolling folds

The alert rule of S also shifts the scores to the recent failure rate. That is not used here: the
Kaggle parts are spread over the whole period, not one batch after the training parts.

The MCC expected on Kaggle comes from four random folds of the train and valid parts, because the
Kaggle parts are interleaved in time with them. The Kaggle score is an external check and never
drives a model choice.

Writes data/submissions/*.csv (git-ignored) and docs/results/kaggle_submission_v3.md.

Usage: uv run python scripts/experiments/kaggle_submission_v3.py
"""

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, matthews_corrcoef

from src.calibration import theory_threshold
from src.features import (
    category_value_counts,
    counts_with_flag,
    fit_category_codes,
    keep_part_sql,
    kept_columns,
    load_category_codes,
    load_features,
    load_ids,
)
from src.featurize import FeatureSpec
from src.fold_data import load_fold_data
from src.fold_report import COST_FN, COST_FP
from src.kaggle import pool_positions, random_fold, test_part_features, write_submission
from src.metrics import best_mcc_threshold, cost_at
from src.my_dirs import DATA, PARQUET, RESULTS, raw_csv
from src.reporting import md_table
from src.splits import load_timeline, rolling_folds
from src.working_model import POOL_PCT, SCORES, WORKERS, fit, matrices

OUT = DATA / "submissions"


def category_candidates(tl: pd.DataFrame) -> list[str]:
    """Categorical columns of S, chosen on the first training block as in the folds."""
    first = tl.Id.to_numpy()[rolling_folds(tl)[0].train]
    return list(fit_category_codes(category_value_counts(first)))


def random_fold_scores(k: int) -> tuple[np.ndarray, np.ndarray]:
    """Labels and scores of S on random fold ``k``."""
    tl = load_timeline()
    d = load_fold_data(
        random_fold(tl, k),
        tl.Id.to_numpy(),
        kept_columns(),
        counts_with_flag(),
        category_candidates(tl),
        pass_pct=POOL_PCT,
    )
    a, b = matrices(d)
    return d.y_eval, fit(a, d.y_train).predict(b)


def score_kaggle_parts() -> tuple[pd.Series, int]:
    """Probability of S per Kaggle test part, and the number of parts available to fit on."""
    tl = load_timeline()
    fit_ids, cols = tl.Id.to_numpy()[pool_positions(tl)], kept_columns()
    levels = fit_category_codes(category_value_counts(fit_ids, columns=category_candidates(tl)))
    keep = keep_part_sql(POOL_PCT, "n")
    x, y, _ = load_features(keep, cols, counts_with_flag(), fit_ids)
    x = pd.concat([x, load_category_codes(load_ids(keep, fit_ids), levels)], axis=1)
    model = fit(x, y)
    names = pq.ParquetFile(PARQUET / "train_numeric.parquet").schema_arrow.names
    spec = FeatureSpec([c for c in names if c not in ("Id", "Response")], cols, levels)
    parts = []
    for ids, xt in test_part_features(spec):
        assert list(xt.columns) == list(x.columns)
        parts.append(pd.Series(model.predict(xt), index=ids))
    return pd.concat(parts), len(fit_ids)


def main() -> None:
    t0 = time.time()
    rolling = pd.read_parquet(PARQUET / SCORES)
    y_roll, p_roll = rolling.Response.to_numpy(), rolling.p.to_numpy()
    with ProcessPoolExecutor(WORKERS) as pool:
        out = list(pool.map(random_fold_scores, range(4)))
    y_rand, p_rand = (np.concatenate(v) for v in zip(*out, strict=True))
    print(f"random folds done ({time.time() - t0:.0f}s)", flush=True)

    p, n_fit = score_kaggle_parts()
    print(f"Kaggle parts scored ({time.time() - t0:.0f}s)", flush=True)

    sample_ids = pd.read_csv(raw_csv("sample_submission")).Id
    thresholds = {
        "rule": theory_threshold(COST_FP, COST_FN),
        "mcc": best_mcc_threshold(y_roll, p_roll)[0],
    }
    rows = []
    for name, thr in thresholds.items():
        file = f"submission_S81_{name}.csv"
        back = write_submission(p >= thr, sample_ids, OUT / file)
        cost = cost_at(y_roll, p_roll, thr, COST_FP, COST_FN) / (y_roll.sum() * COST_FN)
        rows.append(
            {
                "file": file,
                "threshold": f"p >= {thr:.2%}",
                "flagged": f"{back.Response.sum():,} ({back.Response.mean():.3%})",
                "flagged, random folds": f"{(p_rand >= thr).mean():.3%}",
                "MCC, rolling folds": f"{matthews_corrcoef(y_roll, p_roll >= thr):.3f}",
                "MCC, random folds (expected on Kaggle)": (
                    f"{matthews_corrcoef(y_rand, p_rand >= thr):.3f}"
                ),
                "cost vs nothing, rolling": f"{cost:.1%}",
            }
        )
    text = [
        "# Kaggle submission files after week 8.1 (provisional)",
        "",
        "Generated by `scripts/experiments/kaggle_submission_v3.py`. Model S with the settings of "
        f"week 8.1, fitted on the train and valid parts only ({n_fit:,} parts); our own test "
        f"split was not read. {len(p):,} Kaggle parts.",
        "",
        md_table(pd.DataFrame(rows)),
        "",
        "PR-AUC: rolling folds "
        f"{average_precision_score(y_roll, p_roll):.4f}, random folds "
        f"{average_precision_score(y_rand, p_rand):.4f}. The MCC threshold comes from the "
        "rolling folds, so its rolling MCC is slightly optimistic. Scores are not shifted to the "
        "recent failure rate, because the Kaggle parts are spread over the whole period. The "
        "Kaggle score is an external check and never drives a model choice.",
    ]
    (RESULTS / "kaggle_submission_v3.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

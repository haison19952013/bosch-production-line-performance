"""The working model S: its settings, how it is fitted, and its scores on the rolling folds.

The settings are in ``configs/model_s.toml``. They date from week 8.1 and were found by
``scripts/experiments/bayes_search.py`` (see docs/results/bayes_search.md): every failure, about 33
random passes per failure drawn again for each seed, no failure weight, and 277 slow trees of
depth 4. The columns are those of week 7.1. The settings before that are
``src.fold_data.WEEK7_PARAMS``. ``src/train.py`` saves a trained S as a folder.
"""

import tomllib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.calibration import odds_correction
from src.features import (
    category_value_counts,
    counts_with_flag,
    fit_category_codes,
    keep_part_sql,
    kept_columns,
    load_category_codes,
    load_features,
    load_ids,
    raw_numeric_columns,
)
from src.featurize import FeatureSpec
from src.fold_data import FoldData, load_fold_data
from src.my_dirs import CONFIGS
from src.sampling import undersample
from src.splits import assert_no_test, load_timeline, rolling_folds

CONFIG = tomllib.loads((CONFIGS / "model_s.toml").read_text(encoding="utf-8"))
POOL_PCT = CONFIG["training"]["pool_pct"]
FAILURES_PER_PASS = CONFIG["training"]["failures_per_pass"]
SEEDS = tuple(CONFIG["training"]["seeds"])
PARAMS = CONFIG["xgboost"]
# Folds fitted at the same time. With 5 threads and up to 4 GB each, this keeps training under half
# of the CPU (20 threads) and memory (32 GB) of this machine.
WORKERS = 2
SCORES = "working_model_fold_scores.parquet"
WEEK7_SCORES = "working_model_fold_scores_week7.parquet"  # S before week 8.1


@dataclass
class WorkingModel:
    """Fitted seeds of S and the share of all passes each of them was trained on."""

    models: list[XGBClassifier]
    pass_share: float

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """Failure probability: seeds averaged, then corrected for the under-sampling."""
        raw = np.mean([m.predict_proba(x)[:, 1] for m in self.models], axis=0)
        return odds_correction(raw, self.pass_share, 1.0)


def fit(
    x: pd.DataFrame, y: np.ndarray, seeds: tuple[int, ...] | None = None, config: dict = CONFIG
) -> WorkingModel:
    """Fit S on every failure and a ``pool_pct`` % share of the passes in ``x``.

    Each seed (default: those of ``config``) draws its own passes from them. If there are fewer
    than wanted, all are used.
    """
    training = config["training"]
    in_pool = int((y == 0).sum())
    kept = min(int(y.sum() / training["failures_per_pass"]), in_pool)
    models = [
        XGBClassifier(random_state=s, enable_categorical=True, **config["xgboost"]).fit(
            *undersample(x, y, kept, s)
        )
        for s in (training["seeds"] if seeds is None else seeds)
    ]
    return WorkingModel(models, kept / in_pool * training["pool_pct"] / 100)


def category_candidates(tl: pd.DataFrame) -> list[str]:
    """Categorical columns of S, chosen on the training parts of the first rolling fold."""
    first = tl.Id.to_numpy()[rolling_folds(tl)[0].train]
    return list(fit_category_codes(category_value_counts(first)))


def load_training(
    ids: np.ndarray, candidates: list[str], pool_pct: int = POOL_PCT
) -> tuple[pd.DataFrame, np.ndarray, FeatureSpec]:
    """What ``fit`` needs for the parts in ``ids``, and the spec to build the same columns later.

    Rows are every failure and ``pool_pct`` % of the passes; the levels of the ``candidates`` are
    fitted on all of ``ids``. Read from the saved tables, which hold what ``build_features`` gives.
    """
    levels = fit_category_codes(category_value_counts(ids, columns=candidates))
    spec = FeatureSpec(raw_numeric_columns(), kept_columns(), levels)
    keep = keep_part_sql(pool_pct, "n")
    x, y, _ = load_features(keep, spec.kept_columns, counts_with_flag(), ids)
    x = pd.concat([x, load_category_codes(load_ids(keep, ids), levels)], axis=1)
    return x, y, spec


def load_fold(k: int) -> FoldData:
    """Fold ``k`` (0 to 3) with the columns of S; stops on any test part."""
    tl = load_timeline()
    folds = rolling_folds(tl)
    ids, labels = tl.Id.to_numpy(), tl.split.to_numpy()
    assert_no_test(labels[folds[k].train])
    assert_no_test(labels[folds[k].evaluate])
    return load_fold_data(
        folds[k],
        ids,
        kept_columns(),
        counts_with_flag(),
        category_candidates(tl),
        pass_pct=POOL_PCT,
    )


def matrices(d: FoldData) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All columns of S for the training and the evaluation parts of a fold."""
    return (
        pd.concat([d.x_train, d.cat_train], axis=1),
        pd.concat([d.x_eval, d.cat_eval], axis=1),
    )


def fold_scores(k: int) -> pd.DataFrame:
    """Id, fold, label and probability of S for every part of evaluation block ``k``."""
    d = load_fold(k)
    a, b = matrices(d)
    p = fit(a, d.y_train).predict(b)
    return pd.DataFrame({"Id": d.ids_eval, "fold": k + 1, "Response": d.y_eval, "p": p})

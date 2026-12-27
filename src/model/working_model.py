"""The XGBoost model: how it is fitted and what it is fitted on.

The settings are in ``config.json`` (see ``src.config``). They date from week 8.1 and were found by
``scripts/experiments/bayes_search.py`` (see docs/results/bayes_search.md): every failure, about 33
random passes per failure drawn again for each seed, no failure weight, and 277 slow trees of
depth 4. The columns are those of week 7.1. ``src/train.py`` saves a trained XGBoost model as a
folder; its scores on the rolling folds, and the settings before week 8.1, are in
``src.research.fold_models``.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from imblearn.under_sampling import RandomUnderSampler
from xgboost import XGBClassifier

from src.config import CONFIG
from src.features.featurize import FeatureSpec
from src.features.tables import (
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
from src.model.calibration import odds_correction
from src.splits import rolling_folds

POOL_PCT = CONFIG["training"]["pool_pct"]
FAILURES_PER_PASS = CONFIG["training"]["failures_per_pass"]
SEEDS = tuple(CONFIG["training"]["seeds"])
PARAMS = CONFIG["xgboost"]


@dataclass
class WorkingModel:
    """Fitted seeds of the XGBoost model and the share of all passes each of them was trained on."""

    models: list[XGBClassifier]
    pass_share: float

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """Failure probability: seeds averaged, then corrected for the under-sampling."""
        raw = np.mean([m.predict_proba(x)[:, 1] for m in self.models], axis=0)
        return odds_correction(raw, self.pass_share, 1.0)


def draw_rows(y: np.ndarray, n_passes: int, seed: int) -> np.ndarray:
    """Row positions of all failures and ``n_passes`` random passes (imbalanced-learn)."""
    sampler = RandomUnderSampler(sampling_strategy={0: n_passes}, random_state=seed)
    sampler.fit_resample(np.arange(len(y)).reshape(-1, 1), y)  # row numbers only, to save memory
    return sampler.sample_indices_


def undersample(x: pd.DataFrame, y: np.ndarray, n_passes: int, seed: int):
    """The parts of ``draw_rows``, as (x, y)."""
    rows = draw_rows(y, n_passes, seed)
    return x.iloc[rows].reset_index(drop=True), y[rows]


def fit(
    x: pd.DataFrame, y: np.ndarray, seeds: tuple[int, ...] | None = None, config: dict = CONFIG
) -> WorkingModel:
    """Fit the XGBoost model on every failure and a ``pool_pct`` % share of the passes in ``x``.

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
    """Categorical columns of the model, chosen on the training parts of the first rolling fold."""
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

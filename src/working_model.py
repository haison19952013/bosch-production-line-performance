"""The working model S: its settings, how it is fitted, and its scores on the rolling folds.

Settings since week 8.1, found by ``scripts/experiments/bayes_search.py`` (see
docs/results/bayes_search.md): every failure, about 33 random passes per failure drawn again for
each seed, no failure weight, and 277 slow trees of depth 4. The columns are those of week 7.1. The
settings before that are ``src.fold_data.WEEK7_PARAMS``.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.calibration import odds_correction
from src.features import category_value_counts, counts_with_flag, fit_category_codes, kept_columns
from src.fold_data import FoldData, load_fold_data
from src.sampling import undersample
from src.splits import assert_no_test, load_timeline, rolling_folds

POOL_PCT = 30  # percent of the passes (hash of Id) that the sampler draws from, to limit memory
FAILURES_PER_PASS = 0.03  # after under-sampling
SEEDS = (0, 1, 2)
# ``n_jobs`` is fixed because the row sampling of XGBoost depends on the thread count
PARAMS = {
    "n_estimators": 277,
    "learning_rate": 0.01,
    "max_depth": 4,
    "min_child_weight": 1.84,
    "subsample": 0.5,
    "colsample_bytree": 0.716,
    "reg_lambda": 0.1,
    "n_jobs": 5,
}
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


def fit(x: pd.DataFrame, y: np.ndarray, seeds: tuple[int, ...] = SEEDS) -> WorkingModel:
    """Fit S on every failure and a ``POOL_PCT`` % share of the passes in ``x``.

    Each seed draws its own passes from them. If there are fewer than wanted, all are used.
    """
    in_pool = int((y == 0).sum())
    kept = min(int(y.sum() / FAILURES_PER_PASS), in_pool)
    models = [
        XGBClassifier(random_state=s, enable_categorical=True, **PARAMS).fit(
            *undersample(x, y, kept, s)
        )
        for s in seeds
    ]
    return WorkingModel(models, kept / in_pool * POOL_PCT / 100)


def load_fold(k: int) -> FoldData:
    """Fold ``k`` (0 to 3) with the columns of S; stops on any test part."""
    tl = load_timeline()
    folds = rolling_folds(tl)
    ids, labels = tl.Id.to_numpy(), tl.split.to_numpy()
    assert_no_test(labels[folds[k].train])
    assert_no_test(labels[folds[k].evaluate])
    candidates = list(fit_category_codes(category_value_counts(ids[folds[0].train])))
    return load_fold_data(
        folds[k], ids, kept_columns(), counts_with_flag(), candidates, pass_pct=POOL_PCT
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

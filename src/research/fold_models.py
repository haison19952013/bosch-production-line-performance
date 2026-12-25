"""Fit and score models on the rolling folds: S, and the older S of week 7.

``SCORES`` holds the saved scores of S for every part of the four evaluation blocks. They are
written by ``scripts/experiments/operating_point.py``.
"""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.features.tables import SAMPLE_PASS_PCT
from src.model.calibration import odds_correction
from src.model.working_model import fit
from src.research.fold_data import load_fold, matrices

# Folds fitted at the same time. With 5 threads and up to 4 GB each, this keeps training under half
# of the CPU (20 threads) and memory (32 GB) of this machine.
WORKERS = 2
SCORES = "working_model_fold_scores.parquet"
WEEK7_SCORES = "working_model_fold_scores_week7.parquet"  # S before week 8.1


def fold_scores(k: int) -> pd.DataFrame:
    """Id, fold, label and probability of S for every part of evaluation block ``k``."""
    d = load_fold(k)
    a, b = matrices(d)
    p = fit(a, d.y_train).predict(b)
    return pd.DataFrame({"Id": d.ids_eval, "fold": k + 1, "Response": d.y_eval, "p": p})


# Working model S of weeks 7.1 to 8.1 (docs/results/training_regime.md), used with 10% of the passes
# and the pass:failure weight. The current S is in ``src.model.working_model``. ``n_jobs`` is
# fixed because the row sampling depends on the thread count.
WEEK7_PARAMS = {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3, "n_jobs": 5}


def fit_seeds(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    scale_pos_weight: float,
    seeds: tuple[int, ...] = (0, 1, 2),
    **params,
) -> list[XGBClassifier]:
    """One XGBoost model per seed.

    ``subsample`` and ``colsample_bytree`` are 0.8 so the seeds give different models (default
    XGBoost ignores the seed). ``params`` are passed to XGBoost; fix ``n_jobs`` for repeatable
    scores, because the row sampling depends on the thread count.
    """
    return [
        XGBClassifier(
            random_state=s,
            scale_pos_weight=scale_pos_weight,
            subsample=0.8,
            colsample_bytree=0.8,
            enable_categorical=True,
            **params,
        ).fit(x_train, y_train)
        for s in seeds
    ]


def score_seeds(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_eval: pd.DataFrame,
    scale_pos_weight: float,
    pass_pct: int = SAMPLE_PASS_PCT,
    seeds: tuple[int, ...] = (0, 1, 2),
    **params,
) -> np.ndarray:
    """Odds-corrected probabilities from XGBoost averaged over seeds (see ``fit_seeds``).

    The scores are averaged before the odds correction for the downsampling and the weight
    (``src.model.calibration``).
    """
    models = fit_seeds(x_train, y_train, scale_pos_weight, seeds, **params)
    raw = np.mean([m.predict_proba(x_eval)[:, 1] for m in models], axis=0)
    return odds_correction(raw, pass_pct / 100, scale_pos_weight)

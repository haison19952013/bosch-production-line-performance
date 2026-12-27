"""Fit and score models on the rolling folds: the model, and the older XGBoost model of week 7.

``SCORES`` holds the saved scores of the XGBoost model for every part of the four evaluation blocks.
They are written by ``scripts/experiments/operating_point.py``.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef
from xgboost import XGBClassifier

from src.config import CONFIG, COST_FN, COST_FP
from src.features.tables import SAMPLE_PASS_PCT
from src.metrics import average_precision, recall_at_rate
from src.model.calibration import odds_correction, theory_threshold
from src.model.operating_point import follow_recent_rate, time_batches
from src.model.working_model import fit
from src.research.fold_data import load_fold, matrices
from src.research.replay import cost
from src.splits import load_timeline, rolling_folds

# Folds fitted at the same time. With 5 threads and up to 4 GB each, this keeps training under half
# of the CPU (20 threads) and memory (32 GB) of this machine.
WORKERS = 2
BATCHES_PER_FOLD = 10  # about 14,200 parts each
SCORES = "working_model_fold_scores.parquet"
WEEK7_SCORES = "working_model_fold_scores_week7.parquet"  # the XGBoost model before week 8.1


def fold_scores(k: int, config: dict = CONFIG) -> pd.DataFrame:
    """Id, fold, label and probability of the model for every part of evaluation block ``k``."""
    d = load_fold(k, config["training"]["pool_pct"])
    a, b = matrices(d)
    p = fit(a, d.y_train, config=config).predict(b)
    return pd.DataFrame({"Id": d.ids_eval, "fold": k + 1, "Response": d.y_eval, "p": p})


def alert_scores(scores: pd.DataFrame) -> pd.Series:
    """The probabilities of ``fold_scores`` as the alert rule of the model sees them, batch by
    batch."""
    tl = load_timeline()
    delay = rolling_folds(tl)[0].delay
    pool = tl[tl.split.isin(["train", "valid"]) & tl.t_max.notna()]
    t_max, y = pool.t_max.to_numpy(), pool.Response.to_numpy()
    t_min = tl.set_index("Id").t_min.loc[scores.Id].to_numpy()
    out = pd.Series(np.nan, index=range(len(scores)))
    for fold in np.unique(scores.fold):
        rows = np.flatnonzero(scores.fold == fold)
        batch = time_batches(t_min[rows], BATCHES_PER_FOLD)
        for b in range(BATCHES_PER_FOLD):
            r = rows[batch == b]
            now = t_min[r].min()
            out[r] = follow_recent_rate(scores.p.to_numpy()[r], now, t_max, y, delay)[0]
    return out


def fold_metrics(scores: pd.DataFrame) -> dict[str, float | list[float]]:
    """The numbers the model is judged by, over all four blocks; ``pr_auc_fold`` is per block."""
    y, p = scores.Response.to_numpy(), scores.p.to_numpy()
    flag = alert_scores(scores).to_numpy() >= theory_threshold(COST_FP, COST_FN)
    each = [average_precision(g.Response.to_numpy(), g.p.to_numpy())
            for _, g in scores.groupby("fold")]  # fmt: skip
    return {
        "pr_auc": average_precision(y, p),
        "recall_top_1pct": recall_at_rate(y, p, 0.01),
        "mcc": float(matthews_corrcoef(y, flag)),
        "cost_vs_nothing": float(cost(y, flag) / (COST_FN * y.sum())),
        "prevalence": float(y.mean()),
        "mean_probability": float(p.mean()),
        "pr_auc_fold": each,
    }


# XGBoost model of weeks 7.1 to 8.1 (docs/results/training_regime.md), used with 10% of the passes
# and the pass:failure weight. The current XGBoost model is in ``src.model.working_model``.
# ``n_jobs`` is fixed because the row sampling depends on the thread count.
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

"""Data for one rolling fold: the sampled training parts and the unsampled evaluation block.

Shared by the fold experiments (`scripts/experiments/*_folds.py`, `fold_baseline.py`). Everything
that is fitted (categorical levels, the pass sample) uses that fold's training parts only.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.calibration import odds_correction
from src.features import (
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
from src.splits import Fold, assert_no_test, load_timeline, rolling_folds

# Working model S since week 7.1 (docs/results/training_regime.md). ``n_jobs`` is fixed because the
# row sampling depends on the thread count.
S_PARAMS = {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3, "n_jobs": 5}


@dataclass
class FoldData:
    """Features, labels and Ids of one fold; frames are ordered by ``Id`` and start at index 0."""

    x_train: pd.DataFrame  # route flag, route counts and the kept raw columns
    y_train: np.ndarray
    cat_train: pd.DataFrame  # categorical columns (category dtype), fitted on the training parts
    ids_train: np.ndarray
    x_eval: pd.DataFrame
    y_eval: np.ndarray
    cat_eval: pd.DataFrame
    ids_eval: np.ndarray
    levels: dict[str, list]
    scale_pos_weight: float  # pass:failure ratio of the training sample


def load_fold_data(
    fold: Fold,
    ids: np.ndarray,
    cols: list[str],
    cnt: pd.DataFrame,
    candidates: list[str],
    min_count: int = 100,
    pass_pct: int = SAMPLE_PASS_PCT,
) -> FoldData:
    """Load a fold: every training failure plus ``pass_pct`` % of the passes, and the whole block.

    ``ids`` are the Ids of the timeline the fold's positions refer to. Categorical levels are
    fitted on all of the fold's training parts (not only the sample) over ``candidates``.
    """
    train_ids, eval_ids = ids[fold.train], ids[fold.evaluate]
    levels = fit_category_codes(category_value_counts(train_ids, columns=candidates), min_count)
    keep = keep_part_sql(pass_pct, "n")
    x_tr, y_tr, _ = load_features(keep, cols, cnt, train_ids)
    ids_tr = load_ids(keep, train_ids)
    x_ev, y_ev, _ = load_features("true", cols, cnt, eval_ids)
    spw = float((len(y_tr) - y_tr.sum()) / y_tr.sum())
    return FoldData(
        x_train=x_tr,
        y_train=y_tr,
        cat_train=load_category_codes(ids_tr, levels),
        ids_train=ids_tr,
        x_eval=x_ev,
        y_eval=y_ev,
        cat_eval=load_category_codes(eval_ids, levels),
        ids_eval=eval_ids,
        levels=levels,
        scale_pos_weight=spw,
    )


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
    (``src.calibration``).
    """
    models = fit_seeds(x_train, y_train, scale_pos_weight, seeds, **params)
    raw = np.mean([m.predict_proba(x_eval)[:, 1] for m in models], axis=0)
    return odds_correction(raw, pass_pct / 100, scale_pos_weight)


def working_model_fold(k: int) -> FoldData:
    """Fold ``k`` (0 to 3) with the columns of the working model S; stops on any test part."""
    tl = load_timeline()
    folds = rolling_folds(tl)
    ids, labels = tl.Id.to_numpy(), tl.split.to_numpy()
    assert_no_test(labels[folds[k].train])
    assert_no_test(labels[folds[k].evaluate])
    candidates = list(fit_category_codes(category_value_counts(ids[folds[0].train])))
    return load_fold_data(folds[k], ids, kept_columns(), counts_with_flag(), candidates)


def working_model_scores(k: int) -> pd.DataFrame:
    """Id, fold, label and corrected probability of S for every part of evaluation block ``k``."""
    d = working_model_fold(k)
    a = pd.concat([d.x_train, d.cat_train], axis=1)
    b = pd.concat([d.x_eval, d.cat_eval], axis=1)
    p = score_seeds(a, d.y_train, b, d.scale_pos_weight, **S_PARAMS)
    return pd.DataFrame({"Id": d.ids_eval, "fold": k + 1, "Response": d.y_eval, "p": p})

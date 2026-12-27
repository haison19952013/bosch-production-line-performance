"""Data for one rolling fold: the sampled training parts and the unsampled evaluation block.

Shared by the fold experiments (`scripts/experiments/*_folds.py`, `fold_baseline.py`). Everything
that is fitted (categorical levels, the pass sample) uses that fold's training parts only.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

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
from src.model.working_model import POOL_PCT, category_candidates
from src.splits import Fold, assert_no_test, load_timeline, rolling_folds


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


def load_fold(k: int, pass_pct: int = POOL_PCT) -> FoldData:
    """Fold ``k`` (0 to 3) with the columns of the XGBoost model; stops on any test part."""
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
        pass_pct=pass_pct,
    )


def matrices(d: FoldData) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All columns of the XGBoost model for the training and the evaluation parts of a fold."""
    return (
        pd.concat([d.x_train, d.cat_train], axis=1),
        pd.concat([d.x_eval, d.cat_eval], axis=1),
    )

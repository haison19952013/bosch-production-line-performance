"""What a tabular foundation model sees of a fold: at most 100 columns and 60,000 labelled parts.

Such a model is not trained on our data. It reads a set of labelled parts (the context) and
predicts new parts from them, so the columns and the parts have to be chosen. Everything here uses
training parts of the fold only.
"""

import numpy as np
import pandas as pd

from src.features.tables import (
    category_value_counts,
    counts_with_flag,
    fit_category_codes,
    keep_part_sql,
    load_category_codes,
    load_features,
    load_ids,
    raw_numeric_columns,
)
from src.model.working_model import POOL_PCT, WorkingModel, category_candidates, fit

MIN_FILL = 0.01  # the rule of scripts/features/select_columns.py


def filled_columns(x: pd.DataFrame, y: np.ndarray, min_fill: float = MIN_FILL) -> list[str]:
    """Columns that are not constant and are filled in at least ``min_fill`` of the passes.

    Passes only, because the pool holds every failure but a sample of the passes.
    """
    fill = x[y == 0].notna().mean()
    return [c for c in x.columns if fill[c] >= min_fill and x[c].min() < x[c].max()]


def rank_columns(model: WorkingModel, k: int) -> list[str]:
    """The ``k`` columns with the highest total gain, averaged over the seeds; never one of 0."""
    each = [pd.Series(m.get_booster().get_score(importance_type="total_gain"), dtype="float64")
            for m in model.models]  # fmt: skip
    gain = pd.concat([g / g.sum() for g in each], axis=1).fillna(0).mean(axis=1)
    return gain.sort_values(ascending=False, kind="stable").index[:k].tolist()


def pool_table(
    tl: pd.DataFrame, train_ids: np.ndarray, k: int | None
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, list], int]:
    """The parts a context is drawn from, with the ``k`` best columns for them (None: every column).

    Every failure and ``POOL_PCT`` % of the passes among ``train_ids``. Returns the table, the
    labels, the Ids, the levels of all categorical columns and the number of columns offered.
    """
    keep = keep_part_sql(POOL_PCT, "n")
    x, y, _ = load_features(keep, raw_numeric_columns(), counts_with_flag(), train_ids)
    ids = load_ids(keep, train_ids)
    levels = fit_category_codes(category_value_counts(train_ids, columns=category_candidates(tl)))
    x = x[filled_columns(x, y)]
    x = pd.concat([x, load_category_codes(ids, levels)], axis=1)
    best = x if k is None else x[rank_columns(fit(x, y), k)].copy()
    return best, y, ids, levels, x.shape[1]


def draw_context(y: np.ndarray, size: int, seed: int) -> tuple[np.ndarray, float]:
    """Row positions of all failures plus random passes, ``size`` in total, in random order.

    Also returns the share of the passes in ``y`` that were drawn, for the odds correction.
    """
    failures, passes = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    wanted = size - len(failures)
    if not 0 < wanted <= len(passes):
        raise ValueError(f"cannot draw {wanted:,} passes from {len(passes):,}")
    rng = np.random.default_rng(seed)
    rows = np.concatenate([failures, rng.choice(passes, wanted, replace=False)])
    return rng.permutation(rows), wanted / len(passes)

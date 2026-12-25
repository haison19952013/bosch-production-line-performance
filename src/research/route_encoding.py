"""Failure rate of a part's route (its visited-station code) as a feature, without leaking labels.

Statistics come from the training parts only. Training rows are encoded out-of-fold, so a row's
own label never enters its value. A leave-one-out encoding does leak, in reverse: it is lower
exactly when the part's own label is 1 (docs/validation_report.md, section 4).
"""

import numpy as np
import pandas as pd

SMOOTHING = 20  # parts' worth of the overall failure rate added to each route
N_FOLDS = 5


def _fold_of(ids: np.ndarray) -> np.ndarray:
    return (np.asarray(ids).astype("int64") * 2654435761 % N_FOLDS).astype(int)


def route_failure_rate(
    path: pd.Series, y: pd.Series, train_ids: np.ndarray, rows: np.ndarray, own: bool
) -> np.ndarray:
    """Smoothed failure rate of the route of each part in ``rows``, from ``train_ids`` only.

    ``path`` and ``y`` are indexed by ``Id``. Use ``own=True`` when ``rows`` are training parts:
    they are split into 5 folds by a hash of ``Id`` and each is encoded from the other four. For
    evaluation rows (``own=False``) all the training parts are used.
    """
    tr = pd.DataFrame({"path": path.loc[train_ids].to_numpy(), "y": y.loc[train_ids].to_numpy()})
    tr["fold"] = _fold_of(train_ids)
    prior = tr.y.mean()
    s, n = tr.groupby("path").y.sum(), tr.groupby("path").y.size()
    p = path.loc[rows].to_numpy()
    ps = pd.Series(p).map(s).fillna(0).to_numpy()
    pn = pd.Series(p).map(n).fillna(0).to_numpy()
    if own:
        keys = pd.MultiIndex.from_arrays([p, _fold_of(rows)])
        ps = ps - tr.groupby(["path", "fold"]).y.sum().reindex(keys).fillna(0).to_numpy()
        pn = pn - tr.groupby(["path", "fold"]).y.size().reindex(keys).fillna(0).to_numpy()
    return (ps + SMOOTHING * prior) / (pn + SMOOTHING)

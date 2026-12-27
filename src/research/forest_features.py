"""Isolation Forest scores as columns (tested in week 7.7, not in the XGBoost model).

One forest is fitted on passes ("how unusual is this part?"), one on failures ("how unusual would it
be among failures?"). Their difference says which of the two groups a part resembles more.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

TREES, SAMPLE, PASSES = 200, 512, 20_000


def filled(x: pd.DataFrame, lowest: pd.Series) -> pd.DataFrame:
    """Numbers only, an empty cell far below every value: a forest should see that it is empty."""
    return codes(x).fillna(lowest - 1).fillna(-1)


def codes(x: pd.DataFrame) -> pd.DataFrame:
    out = x.copy()
    for c in out.select_dtypes("category"):
        out[c] = out[c].cat.codes.replace(-1, np.nan)
    return out.astype("float32")


def views(x: pd.DataFrame) -> dict[str, list[str]]:
    route = [c for c in x.columns if c.startswith(("cnt_", "route"))]
    return {"all": list(x.columns), "route": route}


def _scores(train: pd.DataFrame, y: np.ndarray, new: pd.DataFrame, jobs: int) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    lowest = codes(train).min()
    a, b = filled(train, lowest), filled(new, lowest)
    failures, passes = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    passes = rng.choice(passes, min(PASSES, len(passes)), replace=False)
    out = {}
    for view, columns in views(train).items():
        for name, rows in (("pass", passes), ("fail", failures)):
            forest = IsolationForest(
                n_estimators=TREES,
                max_samples=min(SAMPLE, len(rows)),
                random_state=0,
                n_jobs=jobs,
            )
            forest.fit(a[columns].iloc[rows])
            out[f"forest_{name}_{view}"] = -forest.score_samples(b[columns])  # high: unusual
        out[f"forest_gap_{view}"] = out[f"forest_pass_{view}"] - out[f"forest_fail_{view}"]
    return pd.DataFrame(out, index=new.index)


def forest_columns(
    x: pd.DataFrame,
    y: np.ndarray,
    start: np.ndarray,
    new: pd.DataFrame,
    folds: int = 5,
    jobs: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forest scores for the training parts ``x`` and for the parts ``new``.

    A training part is scored by forests that never saw it or a part with the same ``start`` (a
    copy); otherwise every training failure would look like a typical failure. New parts are scored
    by forests fitted on all training parts.
    """
    group = pd.factorize(start)[0]
    part = np.random.default_rng(0).permutation(group.max() + 1)[group] % folds
    own = [_scores(x[part != k], y[part != k], x[part == k], jobs) for k in range(folds)]
    return pd.concat(own).loc[x.index], _scores(x, y, new, jobs)

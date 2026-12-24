"""Resampling for class imbalance, on top of imbalanced-learn.

Use on training rows only, after the time split. Resampling changes the class mix, so scores need
``src.calibration.odds_correction``: keeping a share ``s`` of the passes and multiplying the
failures by ``m`` (copies, synthetic rows or a weight) inflates the odds by ``m / s``.
"""

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.under_sampling import RandomUnderSampler
from sklearn.neighbors import NearestNeighbors


def undersample(x: pd.DataFrame, y: np.ndarray, n_passes: int, seed: int):
    """All failures and ``n_passes`` random passes (imbalanced-learn), as (x, y)."""
    sampler = RandomUnderSampler(sampling_strategy={0: n_passes}, random_state=seed)
    sampler.fit_resample(np.arange(len(y)).reshape(-1, 1), y)  # row numbers only, to save memory
    rows = sampler.sample_indices_
    return x.iloc[rows].reset_index(drop=True), y[rows]


def fill_missing(fit: pd.DataFrame, *others: pd.DataFrame) -> list[pd.DataFrame]:
    """The frames without missing cells, which ``SMOTENC`` of imbalanced-learn needs.

    Numeric cells get the median of ``fit`` (0 for an empty column), categorical ones the extra
    category ``missing``.
    """
    num = fit.select_dtypes("number").columns
    median = fit[num].median().fillna(0)
    out = []
    for df in (fit, *others):
        filled = {c: df[c].fillna(median[c]).astype("float32") for c in num}
        for c in df.columns.difference(num):
            filled[c] = df[c].cat.add_categories("missing").fillna("missing")
        out.append(pd.DataFrame(filled)[list(df.columns)])
    return out


def smotenc(x: pd.DataFrame, y: np.ndarray, seed: int):
    """Synthetic failures until there are as many as passes; ``x`` must have no missing cells."""
    cats = x.select_dtypes("category").columns.tolist()
    return SMOTENC(cats, random_state=seed).fit_resample(x, y)


def smote_missing(failures: pd.DataFrame, n_new: int, seed: int, k: int = 5) -> pd.DataFrame:
    """``n_new`` synthetic failures between a real failure and one of its ``k`` nearest ones.

    ``SMOTE`` and ``SMOTENC`` of imbalanced-learn reject missing cells, and here most cells are
    missing because a part skips most stations. So neighbours are found on standardized values with
    missing cells set to the mean; a cell is interpolated only if both parts have it, otherwise the
    value of the first part (missing included) stays; categorical columns are copied from the first
    part. A synthetic part therefore always has the route of a real one.
    """
    rng = np.random.default_rng(seed)
    num = failures.select_dtypes("number").columns
    x = failures[num].to_numpy("float32")
    with np.errstate(invalid="ignore"):
        mean = np.nan_to_num(np.nanmean(np.where(np.isnan(x).all(axis=0), 0, x), axis=0))
        sd = np.nan_to_num(np.nanstd(np.where(np.isnan(x).all(axis=0), 0, x), axis=0))
    z = np.nan_to_num((x - mean) / np.where(sd > 0, sd, 1))
    near = NearestNeighbors(n_neighbors=min(k, len(x) - 1) + 1).fit(z).kneighbors(z)[1][:, 1:]
    first = rng.integers(0, len(x), n_new)
    second = near[first, rng.integers(0, near.shape[1], n_new)]
    step = rng.random((n_new, 1), dtype="float32")
    mixed = x[first] + step * (x[second] - x[first])
    out = failures.iloc[first].reset_index(drop=True)
    values = pd.DataFrame(np.where(np.isnan(mixed), x[first], mixed), columns=num)
    return pd.concat([values, out.drop(columns=num)], axis=1)[list(failures.columns)]

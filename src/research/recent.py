"""How far a measurement is from its recent normal value (tested in week 7.7, not in the model).

Uses measurements of earlier parts only, never their results, so there is no waiting for labels.
"""

import numpy as np
import pandas as pd


def recent_median(
    values: np.ndarray, done: np.ndarray, window: int, min_parts: int = 100
) -> np.ndarray:
    """Per part, the median of the last ``window`` measured values of parts done before it.

    ``done`` is the time of a part's last measurement, which is also the moment it is scored. Only
    parts with a strictly earlier ``done`` count, so a part never sees itself or a copy that
    finished with it. Missing where the part has no value itself or fewer than ``min_parts`` came
    before.
    """
    values, done = np.asarray(values, dtype="float64"), np.asarray(done, dtype="float64")
    out = np.full(len(values), np.nan)
    measured = np.flatnonzero(~np.isnan(values))
    measured = measured[np.argsort(done[measured], kind="stable")]
    if len(measured) <= min_parts:
        return out
    rolling = pd.Series(values[measured]).rolling(window, min_periods=min_parts).median()
    before = np.searchsorted(done[measured], done[measured], side="left")
    ok = before >= min_parts
    out[measured[ok]] = rolling.to_numpy()[before[ok] - 1]
    return out

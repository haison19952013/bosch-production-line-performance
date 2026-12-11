"""Time-ordered train / validation / test split.

Parts are ordered by the timestamp of their first measurement (``t_min``), never by ``Id``
(``Id`` is not in production order). Earlier parts train, later parts test.
"""

import numpy as np
import pandas as pd

TRAIN, VALID, TEST, EXCLUDED = "train", "valid", "test", "excluded"


def assign_time_split(t_min: pd.Series, train: float = 0.6, valid: float = 0.2) -> pd.Series:
    """Label each part train, valid or test by where its ``t_min`` falls in time.

    The boundaries are quantiles of ``t_min`` over parts that have one, so the shares are
    approximate when many parts share a timestamp (ties stay on the earlier side). Parts
    with no timestamp cannot be placed in time and are labelled ``excluded``.
    """
    if not (0 < train and 0 <= valid and train + valid < 1):
        raise ValueError("need train > 0 and train + valid < 1")
    known = t_min.dropna()
    b_train, b_valid = known.quantile(train), known.quantile(train + valid)
    label = np.select(
        [t_min.isna(), t_min <= b_train, t_min <= b_valid],
        [EXCLUDED, TRAIN, VALID],
        default=TEST,
    )
    return pd.Series(label, index=t_min.index, name="split")

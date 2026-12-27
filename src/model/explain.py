"""Which stations raised the score of a part: SHAP values of the model, summed per station.

The values say what the model used, not what caused a failure. They are in log-odds and add up,
with the constant, to the score before the correction for under-sampling.
"""

import numpy as np
import pandas as pd
import xgboost as xgb

from src.features.stations import column_group
from src.model.working_model import WorkingModel


def station_contributions(model: WorkingModel, x: pd.DataFrame) -> pd.DataFrame:
    """One row per part, one column per station (or ``route flag``, or the total count).

    ``x`` holds the columns of the XGBoost model from ``build_features``. The seeds are averaged.
    The constant of the model is the same for every part and is left out.
    """
    data = xgb.DMatrix(x, enable_categorical=True)
    values = np.mean(
        [m.get_booster().predict(data, pred_contribs=True) for m in model.models], axis=0
    )
    groups = [column_group(c)[0] for c in x.columns]
    return pd.DataFrame(values[:, :-1], columns=groups).T.groupby(level=0, sort=False).sum().T


def top_stations(contributions: pd.DataFrame, n: int = 3) -> list[list[tuple[str, float]]]:
    """Per part, up to ``n`` stations that raised the score the most, largest first.

    Stations that lowered the score are never listed, so a low-risk part may have fewer.
    """
    names, values = contributions.columns.to_numpy(), contributions.to_numpy()
    order = np.argsort(-values, axis=1, kind="stable")[:, :n]
    return [
        [(str(names[j]), float(row[j])) for j in best if row[j] > 0]
        for row, best in zip(values, order, strict=True)
    ]

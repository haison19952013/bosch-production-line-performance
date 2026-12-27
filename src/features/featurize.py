"""The one function that turns raw part rows into the columns of the XGBoost model.

Training data, batch scoring and later the API all go through ``build_features``, so a part gets the
same columns everywhere. It reads no files and needs nothing but the part's own row and a
``FeatureSpec``, which is fitted on the training parts and saved with the model.
"""

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from src.features.stations import STATION


@dataclass(frozen=True)
class FeatureSpec:
    """What must be known to build the columns of the model. The order of the lists matters."""

    numeric_columns: list[str]  # every raw numeric column, needed to count per station
    kept_columns: list[str]  # raw numeric columns that the XGBoost model uses as they are
    category_levels: dict[str, list[str]]  # raw categorical column -> levels, most common first

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)

    @classmethod
    def from_json(cls, text: str) -> "FeatureSpec":
        return cls(**json.loads(text))

    def raw_columns(self) -> list[str]:
        """Columns a table of parts must have, besides ``Id``."""
        return [*self.numeric_columns, *self.category_levels]


def route_flag(counts: pd.DataFrame) -> pd.Series:
    """True where a part visits L3_S32 and has no measurement at L3_S33 (rule found on train).

    ``counts`` needs the columns ``cnt_L3_S32`` and ``cnt_L3_S33`` (station_counts.parquet).
    """
    return (counts.cnt_L3_S32 > 0) & (counts.cnt_L3_S33 == 0)


def add_route_flag(counts: pd.DataFrame) -> pd.DataFrame:
    """Copy of ``counts`` with ``route_flag`` (0/1, int8) inserted as the first column."""
    out = counts.copy()
    out.insert(0, "route_flag", route_flag(counts).astype("int8"))
    return out


def encode_categories(parts: pd.DataFrame, levels: dict[str, list]) -> pd.DataFrame:
    """Column ``cat_<name>`` per column of ``levels``, rows in the order of ``parts``, index from 0.

    The categories are exactly the given levels; any other value becomes missing.
    """
    out = pd.DataFrame(index=range(len(parts)))
    for c, known in levels.items():
        v = parts[c].where(parts[c].isin(known))
        out[f"cat_{c}"] = pd.Categorical(v.to_numpy(), categories=known)
    return out


def count_stations(parts: pd.DataFrame, numeric_columns: list[str]) -> pd.DataFrame:
    """Number of filled numeric columns per station (``cnt_L0_S0``, ...) and in all (``cnt_total``).

    One row per row of ``parts``; stations are ordered by line and station number.
    """
    keys = [STATION.match(c).groups() for c in numeric_columns]
    stations = sorted(set(keys), key=lambda t: (int(t[0]), int(t[1])))
    position = {s: i for i, s in enumerate(stations)}
    member = np.zeros((len(numeric_columns), len(stations)), dtype="float32")
    member[np.arange(len(keys)), [position[k] for k in keys]] = 1.0
    filled = ~np.isnan(parts[numeric_columns].to_numpy(dtype="float32"))
    out = pd.DataFrame(
        (filled.astype("float32") @ member).astype("int16"),
        columns=[f"cnt_L{line}_S{station}" for line, station in stations],
    )
    out["cnt_total"] = out.sum(axis=1).astype("int16")
    return out


def build_features(parts: pd.DataFrame, spec: FeatureSpec) -> pd.DataFrame:
    """Columns of the model for ``parts``: route flag, station counts, raw columns, categorical
    columns.

    Rows keep the order of ``parts`` and the index starts at 0. Columns are found by name, so their
    order in ``parts`` does not matter and extra ones are ignored. A categorical value outside the
    fitted levels becomes missing.
    """
    missing = [c for c in spec.raw_columns() if c not in parts.columns]
    if missing:
        raise ValueError(f"{len(missing)} columns are missing, for example {missing[:3]}")
    counts = add_route_flag(count_stations(parts, spec.numeric_columns))
    raw = parts[spec.kept_columns].astype("float32").reset_index(drop=True)
    return pd.concat([counts, raw, encode_categories(parts, spec.category_levels)], axis=1)

"""Features that were tested and are not in the model: timing, paths and missing-value flags."""

import warnings

import numpy as np
import pandas as pd

from src.features.stations import group_by_station, line_of
from src.my_dirs import PARQUET


def line_durations(x: np.ndarray, columns: list[str]) -> dict[str, np.ndarray]:
    """Time on each line: last minus first timestamp over the line's date columns.

    ``x`` is parts by date columns (NaN where the part skips a column). A part that never
    reaches a line gets NaN for it. Keys are ``line_dur_L0``, ``line_dur_L1``, ...
    """
    lines: dict[str, list[int]] = {}
    for j, c in enumerate(columns):
        lines.setdefault(line_of(c), []).append(j)
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows stay NaN
        for line, idx in lines.items():
            out[f"line_dur_{line}"] = np.nanmax(x[:, idx], axis=1) - np.nanmin(x[:, idx], axis=1)
    return out


def path_codes(x: np.ndarray, columns: list[str]) -> np.ndarray:
    """Visited-station code per part: one '0'/'1' character per station, in first-seen order.

    A station counts as visited when any of its date columns is filled. Parts with the same
    code took the same route through the line.
    """
    groups = group_by_station(columns)
    visited = np.stack([~np.isnan(x[:, idx]).all(axis=1) for idx in groups.values()], axis=1)
    return np.array(["".join("1" if v else "0" for v in row) for row in visited], dtype=object)


def bucket_paths(codes: pd.Series, train_codes: pd.Series, min_count: int = 100) -> pd.Series:
    """Integer id per path code; codes seen fewer than ``min_count`` times in train share id -1.

    Ids are ranked by train frequency (0 is the most common path), so the table is fit on
    train only. Codes never seen in train also get -1.
    """
    counts = train_codes.value_counts()
    ids = {code: i for i, code in enumerate(counts[counts >= min_count].index)}
    return codes.map(ids).fillna(-1).astype("int16")


def load_timing(prefix: str = "") -> pd.DataFrame:
    """Timing columns per part, indexed by ``Id``: duration, offset, dwell and time per line.

    ``prefix="test_"`` reads the unlabelled Kaggle test parts.
    """
    timing = pd.read_parquet(PARQUET / f"{prefix}date_features.parquet").set_index("Id")
    path = pd.read_parquet(PARQUET / f"{prefix}path_features.parquet").set_index("Id")
    return timing.join(path.filter(like="line_dur_"))


def missing_indicators(x: pd.DataFrame) -> pd.DataFrame:
    """0/1 columns ``na_<column>``: 1 where the value is missing."""
    out = x.isna().astype("int8")
    out.columns = [f"na_{c}" for c in x.columns]
    return out

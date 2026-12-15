"""Shared feature code: station names, the route flag, the sampling rule and the working set.

The working feature set is the route flag, the route counts and the raw numeric columns kept
by the train-only rule (``scripts/features/select_columns.py``). The sampling rule keeps every
failure and a fixed share of passes, chosen by a hash of ``Id`` (``scripts/data/make_sample.py``).
"""

import re

import duckdb
import numpy as np
import pandas as pd

from src.my_dirs import DOCS_DATA, PARQUET

SALT = 20261210  # change to draw a different sample
SAMPLE_PASS_PCT = 10  # percent of passes in the working sample (train_numeric_sample10)
STATION = re.compile(r"L(\d+)_S(\d+)_[FD]\d+$")  # numeric (F) or date (D) column name


def station_of(column: str) -> str:
    """Station of a feature column: ``L3_S32_F3850`` or ``L3_S32_D3851`` -> ``L3_S32``."""
    m = STATION.match(column)
    if m is None:
        raise ValueError(f"not a feature column name: {column!r}")
    line, station = m.groups()
    return f"L{line}_S{station}"


def group_by_station(columns: list[str]) -> dict[str, list[int]]:
    """Positions of the columns at each station, stations in order of first appearance."""
    groups: dict[str, list[int]] = {}
    for j, c in enumerate(columns):
        groups.setdefault(station_of(c), []).append(j)
    return groups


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


def kept_columns() -> list[str]:
    """Numeric columns kept by the train-only rule (docs/data/selected_columns.csv)."""
    sel = pd.read_csv(DOCS_DATA / "selected_columns.csv")
    return sel.loc[sel.keep, "column"].tolist()


def counts_with_flag() -> pd.DataFrame:
    """Route counts per station, indexed by Id, plus ``route_flag`` (visits S32, skips S33)."""
    return add_route_flag(pd.read_parquet(PARQUET / "station_counts.parquet").set_index("Id"))


def keep_part_sql(pass_pct: int, alias: str = "") -> str:
    """SQL condition: every failure plus ``pass_pct`` % of passes, chosen by hash of Id.

    ``alias`` is the table alias holding ``Id`` and ``Response`` (empty for none).
    """
    p = f"{alias}." if alias else ""
    return f"({p}Response = 1 or hash({p}Id + {SALT}) % 100 < {pass_pct})"


def sample_where(split: str, pass_pct: int) -> str:
    """SQL filter: all failures plus ``pass_pct`` % of passes (by hash of Id) in one split."""
    return f"s.split = '{split}' and {keep_part_sql(pass_pct, 'n')}"


def load_features(
    where: str, cols: list[str], cnt: pd.DataFrame
) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    """Features, labels and first-timestamp for the parts matching a SQL ``where`` filter.

    The filter may use ``n`` (train_numeric) and ``s`` (split.parquet). Rows come back ordered
    by ``Id``: DuckDB gives no row order otherwise, and anything that depends on position
    (ties in ``t_min``, for example) would change from run to run.
    """
    q = f"""
        select n.Id, n.Response, s.t_min, {", ".join(cols)}
        from '{(PARQUET / "train_numeric.parquet").as_posix()}' n
        join '{(PARQUET / "split.parquet").as_posix()}' s using (Id)
        where {where}
        order by n.Id
    """
    df = duckdb.connect().execute(q).fetchdf()
    x = cnt.loc[df.Id.to_numpy()].reset_index(drop=True).join(df[cols].astype("float32"))
    return x, df.Response.to_numpy(), pd.Series(df.t_min.to_numpy(), name="t_min")

"""Shared feature code: station names, the route flag, the sampling rule and the working set.

The working feature set is the route flag, the route counts and the raw numeric columns kept
by the train-only rule (``scripts/features/select_columns.py``). The sampling rule keeps every
failure and a fixed share of passes, chosen by a hash of ``Id`` (``scripts/data/make_sample.py``).
"""

import re
import warnings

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
    where: str, cols: list[str], cnt: pd.DataFrame, ids: np.ndarray | None = None
) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    """Features, labels and first-timestamp for the parts matching a SQL ``where`` filter.

    The filter may use ``n`` (train_numeric) and ``s`` (split.parquet). With ``ids``, only those
    parts are kept as well (use ``where="true"`` to select by ``ids`` alone), for example the
    training or evaluation parts of a rolling fold. Rows come back ordered by ``Id``: DuckDB
    gives no row order otherwise, and anything that depends on position (ties in ``t_min``, for
    example) would change from run to run.
    """
    con = duckdb.connect()
    if ids is not None:
        con.register("sel", pd.DataFrame({"Id": np.asarray(ids)}))
        where = f"({where}) and n.Id in (select Id from sel)"
    q = f"""
        select n.Id, n.Response, s.t_min, {", ".join(cols)}
        from '{(PARQUET / "train_numeric.parquet").as_posix()}' n
        join '{(PARQUET / "split.parquet").as_posix()}' s using (Id)
        where {where}
        order by n.Id
    """
    df = con.execute(q).fetchdf()
    x = cnt.loc[df.Id.to_numpy()].reset_index(drop=True).join(df[cols].astype("float32"))
    return x, df.Response.to_numpy(), pd.Series(df.t_min.to_numpy(), name="t_min")


def line_of(column: str) -> str:
    """Production line of a feature column: ``L3_S32_D3851`` -> ``L3``."""
    return station_of(column).split("_")[0]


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


def missing_indicators(x: pd.DataFrame) -> pd.DataFrame:
    """0/1 columns ``na_<column>``: 1 where the value is missing."""
    out = x.isna().astype("int8")
    out.columns = [f"na_{c}" for c in x.columns]
    return out

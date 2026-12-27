"""Read the saved Parquet tables: features, labels, the sampling rule and the categorical levels.

The columns of the XGBoost model are the route flag, the route counts, the raw numeric columns kept
by the train-only rule (``scripts/features/select_columns.py``) and the categorical columns. The
sampling rule keeps every failure and a fixed share of passes, chosen by a hash of ``Id``
(``scripts/data/make_sample.py``).
"""

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.features.featurize import add_route_flag, encode_categories
from src.my_dirs import DOCS_DATA, PARQUET

CATEGORICAL = PARQUET / "train_categorical.parquet"  # Id plus 2,140 text columns (T-codes)
SALT = 20261210  # change to draw a different sample
SAMPLE_PASS_PCT = 10  # percent of passes in the working sample (train_numeric_sample10)


def kept_columns() -> list[str]:
    """Numeric columns kept by the train-only rule (docs/data/selected_columns.csv)."""
    sel = pd.read_csv(DOCS_DATA / "selected_columns.csv")
    return sel.loc[sel.keep, "column"].tolist()


def value_ranges() -> dict[str, list[float]]:
    """Smallest and largest value of every numeric column in the train split.

    Only used to warn about strange input, never as a feature.
    """
    sel = pd.read_csv(DOCS_DATA / "selected_columns.csv")
    rows = zip(sel.column, sel.train_min, sel.train_max, strict=True)
    return {c: [float(low), float(high)] for c, low, high in rows}


def raw_numeric_columns() -> list[str]:
    """Every numeric measurement column, in the order of the raw file."""
    names = pq.read_schema(PARQUET / "train_numeric.parquet").names
    return [c for c in names if c not in ("Id", "Response")]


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
        select n.Id, n.Response, s.t_min{"".join(", " + c for c in cols)}
        from '{(PARQUET / "train_numeric.parquet").as_posix()}' n
        join '{(PARQUET / "split.parquet").as_posix()}' s using (Id)
        where {where}
        order by n.Id
    """
    df = con.execute(q).fetchdf()
    x = cnt.loc[df.Id.to_numpy()].reset_index(drop=True).join(df[cols].astype("float32"))
    return x, df.Response.to_numpy(), pd.Series(df.t_min.to_numpy(), name="t_min")


def load_ids(where: str, ids: np.ndarray | None = None) -> np.ndarray:
    """``Id`` of the parts ``load_features`` would return for the same arguments, in its order."""
    con = duckdb.connect()
    if ids is not None:
        con.register("sel", pd.DataFrame({"Id": np.asarray(ids)}))
        where = f"({where}) and n.Id in (select Id from sel)"
    q = f"""
        select n.Id
        from '{(PARQUET / "train_numeric.parquet").as_posix()}' n
        join '{(PARQUET / "split.parquet").as_posix()}' s using (Id)
        where {where}
        order by n.Id
    """
    return con.execute(q).fetchdf().Id.to_numpy()


def category_value_counts(
    ids: np.ndarray,
    columns: list[str] | None = None,
    path=CATEGORICAL,
    batch_size: int = 100_000,
) -> dict[str, pd.Series]:
    """How many of the parts in ``ids`` take each value, per categorical column (nulls not counted).

    Reads the Parquet file in batches, so the 2,140 text columns never sit in memory at once.
    ``columns`` limits the scan (default: every column).
    """
    pf = pq.ParquetFile(path)
    names = columns if columns is not None else [c for c in pf.schema_arrow.names if c != "Id"]
    wanted = pa.array(np.asarray(ids))
    totals: dict[str, dict] = {c: {} for c in names}
    for batch in pf.iter_batches(batch_size=batch_size, columns=["Id", *names]):
        batch = batch.filter(pc.is_in(batch.column("Id"), value_set=wanted))
        for c in names:
            vc = pc.value_counts(batch.column(c).drop_null())
            acc = totals[c]
            for v, n in zip(
                vc.field("values").to_pylist(), vc.field("counts").to_pylist(), strict=True
            ):
                acc[v] = acc.get(v, 0) + n
    return {c: pd.Series(t, dtype="int64") for c, t in totals.items()}


def fit_category_codes(counts: dict[str, pd.Series], min_count: int = 100) -> dict[str, list]:
    """Levels per column, most common first: values seen at least ``min_count`` times.

    Fit on the training parts only. A column with fewer than two such levels carries no
    information beyond a presence flag (the route counts already hold that) and is dropped.
    """
    levels = {}
    for c, s in counts.items():
        common = s[s >= min_count].sort_values(ascending=False, kind="stable")
        if len(common) >= 2:
            levels[c] = common.index.tolist()
    return levels


def load_category_codes(ids: np.ndarray, levels: dict[str, list], path=CATEGORICAL) -> pd.DataFrame:
    """Categorical features for the parts in ``ids``, ordered by ``Id`` (as ``load_features``).

    Each column ``cat_<name>`` has a fixed set of categories from ``fit_category_codes``; a value
    outside it (rare in training, or never seen) becomes missing.
    """
    t = pq.read_table(path, columns=["Id", *levels]).to_pandas().set_index("Id")
    return encode_categories(t.loc[np.sort(np.asarray(ids))], levels)

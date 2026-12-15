"""Load the working feature set (route flag + route counts + kept raw columns) from Parquet.

Selection rules live elsewhere: the kept columns come from ``scripts/select_columns.py``
(train split only) and the sampling rule from ``scripts/make_sample.py``.
"""

import duckdb
import numpy as np
import pandas as pd

from src.my_dirs import DOCS_DATA, PARQUET

SALT = 20261210  # same as make_sample.py


def kept_columns() -> list[str]:
    sel = pd.read_csv(DOCS_DATA / "selected_columns.csv")
    return sel.loc[sel.keep, "column"].tolist()


def counts_with_flag() -> pd.DataFrame:
    """Route counts per station, indexed by Id, plus ``route_flag`` (visits S32, skips S33)."""
    cnt = pd.read_parquet(PARQUET / "station_counts.parquet").set_index("Id")
    cnt.insert(0, "route_flag", ((cnt.cnt_L3_S32 > 0) & (cnt.cnt_L3_S33 == 0)).astype("int8"))
    return cnt


def sample_where(split: str, pass_pct: int) -> str:
    """SQL filter: all failures plus ``pass_pct`` % of passes (by hash of Id) in one split."""
    return f"s.split = '{split}' and (n.Response = 1 or hash(n.Id + {SALT}) % 100 < {pass_pct})"


def load_features(
    where: str, cols: list[str], cnt: pd.DataFrame
) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    """Features, labels and first-timestamp for the parts matching a SQL ``where`` filter.

    The filter may use ``n`` (train_numeric) and ``s`` (split.parquet).
    """
    q = f"""
        select n.Id, n.Response, s.t_min, {", ".join(cols)}
        from '{(PARQUET / "train_numeric.parquet").as_posix()}' n
        join '{(PARQUET / "split.parquet").as_posix()}' s using (Id)
        where {where}
    """
    df = duckdb.connect().execute(q).fetchdf()
    x = cnt.loc[df.Id.to_numpy()].reset_index(drop=True).join(df[cols].astype("float32"))
    return x, df.Response.to_numpy(), pd.Series(df.t_min.to_numpy(), name="t_min")

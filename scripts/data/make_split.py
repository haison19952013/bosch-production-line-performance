"""Write data/parquet/split.parquet: Id, Response, t_min, split (train/valid/test/excluded).

The split is by first timestamp (earliest 60% train, next 20% valid, last 20% test). It is
defined on all parts, so every model in the project is scored on the same holdout.

Usage: uv run python scripts/data/make_split.py
"""

import duckdb
import pandas as pd

from src.my_dirs import PARQUET
from src.splits import assign_time_split

NUMERIC = (PARQUET / "train_numeric.parquet").as_posix()
SUMMARY = PARQUET / "train_date_summary.parquet"
OUT = PARQUET / "split.parquet"


def main() -> None:
    labels = duckdb.connect().sql(f"select Id, Response from '{NUMERIC}'").df()
    t = pd.read_parquet(SUMMARY, columns=["Id", "t_min"])
    d = labels.merge(t, on="Id", how="left")
    assert len(d) == len(labels) and d.Id.is_unique
    d["split"] = assign_time_split(d.t_min)
    d.to_parquet(OUT, index=False)

    g = d.groupby("split").agg(
        parts=("Id", "size"),
        failures=("Response", "sum"),
        rate=("Response", "mean"),
        t_from=("t_min", "min"),
        t_to=("t_min", "max"),
    )
    g["rate"] = g.rate.map("{:.3%}".format)
    print(g.loc[["train", "valid", "test", "excluded"]].to_string())
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

"""Convert the raw Bosch CSVs to Parquet with DuckDB (streaming, never loads into pandas).

Usage: uv run python scripts/data/convert_to_parquet.py train_numeric [train_date ...]
"""

import sys
from pathlib import Path

import duckdb

from src.my_dirs import PARQUET, raw_csv


def convert(name: str) -> Path:
    src, dst = raw_csv(name), PARQUET / f"{name}.parquet"
    PARQUET.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    # Explicit types: auto-detection can guess VARCHAR for columns that are empty in the sample.
    header = con.sql(
        f"select * from read_csv('{src.as_posix()}', header=true, sample_size=1) limit 0"
    )
    types = {}
    for col in header.columns:
        if col == "Id":
            types[col] = "BIGINT"
        elif col == "Response":
            types[col] = "TINYINT"
        elif name.endswith("categorical"):
            types[col] = "VARCHAR"
        else:
            types[col] = "DOUBLE"
    con.execute(
        f"""
        copy (select * from read_csv('{src.as_posix()}', header=true, types={types}))
        to '{dst.as_posix()}' (format parquet, compression zstd, row_group_size 100000)
        """
    )
    return dst


if __name__ == "__main__":
    for n in sys.argv[1:] or ["train_numeric"]:
        print(n, "->", convert(n))

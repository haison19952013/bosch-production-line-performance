"""Build the working dataset: every failed part plus a fixed 10% of passed parts.

Only for fast iteration. Never report scores on it: evaluate on the full, unsampled
data (train_numeric.parquet, left untouched). Sampling is by hash of Id, so it is
reproducible and does not depend on row order or a random state.
The rule and its salt live in src/features.py (keep_part_sql), shared with the training code.

Usage: uv run python scripts/data/make_sample.py
"""

import duckdb

from src.features.tables import SAMPLE_PASS_PCT, keep_part_sql
from src.my_dirs import PARQUET

FULL = (PARQUET / "train_numeric.parquet").as_posix()
OUT = PARQUET / "train_numeric_sample10.parquet"


def main() -> None:
    con = duckdb.connect()
    con.execute(
        f"""
        copy (
            select * from '{FULL}'
            where {keep_part_sql(SAMPLE_PASS_PCT)}
        ) to '{OUT.as_posix()}' (format parquet, compression zstd, row_group_size 100000)
        """
    )
    n, fails, passes = con.execute(
        f"select count(*), sum(Response), sum(1 - Response) from '{OUT.as_posix()}'"
    ).fetchall()[0]
    total_passes = con.execute(f"select sum(1 - Response) from '{FULL}'").fetchall()[0][0]
    print(f"wrote {OUT}")
    print(f"rows={n:,} failures={fails:,} passes={passes:,} ({passes / total_passes:.2%})")
    print(f"failure rate in sample={fails / n:.2%} (full data 0.58%): not representative")


if __name__ == "__main__":
    main()

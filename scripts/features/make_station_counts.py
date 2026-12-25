"""Count non-null numeric measurements per part and per station.

Writes data/parquet/station_counts.parquet (train parts) or, with the argument `test`,
data/parquet/test_station_counts.parquet (the unlabelled Kaggle test parts): Id, one column
`cnt_L{line}_S{station}` per station in the numeric file, and `cnt_total`. Uses no labels, so it
carries no leakage risk by itself. These counts describe the part's route; the logistic baseline
and the working model use them. The test file must have the same station columns as the train
file; the script stops if it does not.

Usage: uv run python scripts/features/make_station_counts.py [test]
"""

import sys

import pandas as pd
import pyarrow.parquet as pq

from src.features.featurize import count_stations
from src.my_dirs import PARQUET


def write_counts(src, out_path, expected_columns=None) -> pd.DataFrame:
    pf = pq.ParquetFile(src)
    feats = [c for c in pf.schema_arrow.names if c not in ("Id", "Response")]
    parts = []
    for b in pf.iter_batches(batch_size=20_000):
        df = b.to_pandas()
        counts = count_stations(df, feats)
        counts.insert(0, "Id", df["Id"].to_numpy())
        parts.append(counts)
    out = pd.concat(parts, ignore_index=True)
    if expected_columns is not None and list(out.columns) != list(expected_columns):
        raise SystemExit("the test file has different station columns from the train file")
    out.to_parquet(out_path, index=False)
    return out


def main() -> None:
    if sys.argv[1:] == ["test"]:
        train_cols = pq.ParquetFile(PARQUET / "station_counts.parquet").schema_arrow.names
        out = write_counts(
            PARQUET / "test_numeric.parquet", PARQUET / "test_station_counts.parquet", train_cols
        )
        print(f"wrote test_station_counts.parquet: {len(out):,} parts")
    else:
        out = write_counts(PARQUET / "train_numeric.parquet", PARQUET / "station_counts.parquet")
        print(f"wrote station_counts.parquet: {len(out):,} parts, {out.shape[1] - 2} stations")
        print(f"mean total count {out.cnt_total.mean():.1f} (profile said 183.1)")


if __name__ == "__main__":
    main()

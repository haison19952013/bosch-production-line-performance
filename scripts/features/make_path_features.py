"""Path features from the date file (no labels used, no absolute time).

For each part:
- `line_dur_L{n}`: last minus first timestamp on line n (empty when the part skips the line).
- `n_stations`: how many stations the part visited.
- `path_code`: one 0/1 character per station (visited or not); parts with the same code took
  the same route. Rare codes are bucketed later, inside the training split
  (`src.research.extra_features.bucket_paths`).

Writes data/parquet/path_features.parquet or, with the argument `test`,
data/parquet/test_path_features.parquet (unlabelled Kaggle test parts). The test file must have the
same columns in the same order as the train file; the script stops if it does not.

Usage: uv run python scripts/features/make_path_features.py [test]
"""

import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.features.stations import group_by_station
from src.my_dirs import PARQUET
from src.research.extra_features import line_durations, path_codes


def main() -> None:
    test = sys.argv[1:] == ["test"]
    train_columns = pq.ParquetFile(PARQUET / "train_date.parquet").schema_arrow.names
    pf = pq.ParquetFile(PARQUET / ("test_date.parquet" if test else "train_date.parquet"))
    if pf.schema_arrow.names != train_columns:
        raise SystemExit("the test file has different columns from the train file")
    cols = [c for c in train_columns if c != "Id"]
    n_groups = len(group_by_station(cols))

    parts = []
    for b in pf.iter_batches(batch_size=20_000):
        df = b.to_pandas()
        x = df[cols].to_numpy(dtype="float32")
        feats = pd.DataFrame(line_durations(x, cols)).astype("float32")
        codes = path_codes(x, cols)
        feats["n_stations"] = np.array([c.count("1") for c in codes], dtype="int16")
        feats["path_code"] = codes
        feats.insert(0, "Id", df["Id"].to_numpy())
        parts.append(feats)
    out = pd.concat(parts, ignore_index=True)
    name = "test_path_features.parquet" if test else "path_features.parquet"
    out.to_parquet(PARQUET / name, index=False)
    print(
        f"{len(out):,} parts, {n_groups} stations, {out.path_code.nunique():,} distinct paths, "
        f"{out.shape[1] - 2} numeric feature columns"
    )


if __name__ == "__main__":
    main()

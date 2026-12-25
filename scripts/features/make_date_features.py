"""Timing features from the date file (no labels used, no absolute time).

For each part:
- `duration`: last minus first timestamp over all stations.
- for each station: `off_{station}` = first timestamp at the station minus the part's first
  timestamp (how far into its journey the part reached the station), and `dwell_{station}` =
  last minus first timestamp at the station (0 for most parts; large values are rare).
Empty when the part skips the station (dwell empty too).

Absolute time (`t_min` itself) is deliberately NOT a feature: the test split lies in the
future, so a model keyed on absolute time cannot carry over.

Writes data/parquet/date_features.parquet or, with the argument `test`,
data/parquet/test_date_features.parquet (unlabelled Kaggle test parts). The test file must have the
same columns in the same order as the train file; the script stops if it does not.

Usage: uv run python scripts/features/make_date_features.py [test]
"""

import sys
import warnings

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.features.stations import group_by_station
from src.my_dirs import PARQUET


def main() -> None:
    test = sys.argv[1:] == ["test"]
    train_columns = pq.ParquetFile(PARQUET / "train_date.parquet").schema_arrow.names
    pf = pq.ParquetFile(PARQUET / ("test_date.parquet" if test else "train_date.parquet"))
    if pf.schema_arrow.names != train_columns:
        raise SystemExit("the test file has different columns from the train file")
    cols = [c for c in train_columns if c != "Id"]
    groups = group_by_station(cols)

    ids, parts = [], []
    for b in pf.iter_batches(batch_size=20_000):
        df = b.to_pandas()
        x = df[cols].to_numpy(dtype="float32")
        feats = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows stay NaN
            t0 = np.nanmin(x, axis=1)
            feats["duration"] = np.nanmax(x, axis=1) - t0
            for g, idx in groups.items():
                lo = np.nanmin(x[:, idx], axis=1)
                hi = np.nanmax(x[:, idx], axis=1)
                feats[f"off_{g}"] = lo - t0
                feats[f"dwell_{g}"] = hi - lo
        ids.append(df["Id"].to_numpy())
        parts.append(pd.DataFrame(feats).astype("float32"))
    out = pd.concat(parts, ignore_index=True)
    out.insert(0, "Id", np.concatenate(ids))
    name = "test_date_features.parquet" if test else "date_features.parquet"
    out.to_parquet(PARQUET / name, index=False)
    print(f"{len(out):,} parts, {len(groups)} stations, {out.shape[1] - 1} feature columns")


if __name__ == "__main__":
    main()

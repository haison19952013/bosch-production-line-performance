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

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.features import STATION
from src.my_dirs import PARQUET


def count_stations(src, out_path, expected_columns=None) -> pd.DataFrame:
    pf = pq.ParquetFile(src)
    feats = [c for c in pf.schema_arrow.names if c not in ("Id", "Response")]
    stations = sorted(
        {STATION.match(c).groups() for c in feats}, key=lambda t: (int(t[0]), int(t[1]))
    )
    index = {s: i for i, s in enumerate(stations)}
    # 0/1 matrix mapping each feature column to its station
    m = np.zeros((len(feats), len(stations)), dtype="float32")
    for j, c in enumerate(feats):
        m[j, index[STATION.match(c).groups()]] = 1.0

    ids, counts = [], []
    for b in pf.iter_batches(batch_size=20_000):
        df = b.to_pandas()
        ids.append(df["Id"].to_numpy())
        present = (~np.isnan(df[feats].to_numpy(dtype="float32"))).astype("float32")
        counts.append(present @ m)
    out = pd.DataFrame(
        np.vstack(counts).astype("int16"), columns=[f"cnt_L{li}_S{st}" for li, st in stations]
    )
    out.insert(0, "Id", np.concatenate(ids))
    out["cnt_total"] = out.drop(columns="Id").sum(axis=1).astype("int16")
    if expected_columns is not None and list(out.columns) != list(expected_columns):
        raise SystemExit("the test file has different station columns from the train file")
    out.to_parquet(out_path, index=False)
    return out


def main() -> None:
    if sys.argv[1:] == ["test"]:
        train_cols = pq.ParquetFile(PARQUET / "station_counts.parquet").schema_arrow.names
        out = count_stations(
            PARQUET / "test_numeric.parquet", PARQUET / "test_station_counts.parquet", train_cols
        )
        print(f"wrote test_station_counts.parquet: {len(out):,} parts")
    else:
        out = count_stations(PARQUET / "train_numeric.parquet", PARQUET / "station_counts.parquet")
        print(f"wrote station_counts.parquet: {len(out):,} parts, {out.shape[1] - 2} stations")
        print(f"mean total count {out.cnt_total.mean():.1f} (profile said 183.1)")


if __name__ == "__main__":
    main()

"""Timestamp summary of the unlabelled Kaggle test parts (no labels exist for them).

Streams `data/test_date.csv` with pyarrow and writes data/parquet/test_date_summary.parquet
(Id, t_min, t_max, n_dates), the same columns as `train_date_summary.parquet`. These parts sit in
the same production period, interleaved with the training parts. They are used only to complete
the population around each labelled part for the neighbour benchmark (`src/neighbours.py`); they
are not our "test split" and have no `Response`.

Usage: uv run python scripts/data/make_test_date_summary.py
"""

import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pv

from src.my_dirs import PARQUET, raw_csv

OUT = PARQUET / "test_date_summary.parquet"


def main() -> None:
    src = raw_csv("test_date")
    with open(src) as f:
        header = f.readline().strip().split(",")
    types = {c: pa.float64() for c in header}
    types["Id"] = pa.int64()
    reader = pv.open_csv(
        src,
        read_options=pv.ReadOptions(block_size=64 << 20),
        convert_options=pv.ConvertOptions(column_types=types),
    )
    parts = []
    for batch in reader:
        df = batch.to_pandas()
        ids = df.pop("Id").to_numpy()
        v = df.to_numpy(dtype="float64")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows stay NaN
            lo, hi = np.nanmin(v, axis=1), np.nanmax(v, axis=1)
        n = (~np.isnan(v)).sum(axis=1)
        parts.append(pd.DataFrame({"Id": ids, "t_min": lo, "t_max": hi, "n_dates": n}))
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(OUT, index=False)
    print(f"{len(out):,} parts, {int((out.n_dates == 0).sum()):,} with no timestamp -> {OUT}")


if __name__ == "__main__":
    main()

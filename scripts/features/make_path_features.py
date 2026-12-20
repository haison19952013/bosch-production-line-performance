"""Path features from the date file (no labels used, no absolute time).

For each part:
- `line_dur_L{n}`: last minus first timestamp on line n (empty when the part skips the line).
- `n_stations`: how many stations the part visited.
- `path_code`: one 0/1 character per station (visited or not); parts with the same code took
  the same route. Rare codes are bucketed later, inside the training split
  (`src.features.bucket_paths`).

Writes data/parquet/path_features.parquet.

Usage: uv run python scripts/features/make_path_features.py
"""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.features import group_by_station, line_durations, path_codes
from src.my_dirs import PARQUET


def main() -> None:
    pf = pq.ParquetFile(PARQUET / "train_date.parquet")
    cols = [c for c in pf.schema_arrow.names if c != "Id"]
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
    out.to_parquet(PARQUET / "path_features.parquet", index=False)
    print(
        f"{len(out):,} parts, {n_groups} stations, {out.path_code.nunique():,} distinct paths, "
        f"{out.shape[1] - 2} numeric feature columns"
    )


if __name__ == "__main__":
    main()

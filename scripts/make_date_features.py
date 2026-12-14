"""Timing features from the date file (no labels used, no absolute time).

For each part:
- `duration`: last minus first timestamp over all stations.
- for each station: `off_{station}` = first timestamp at the station minus the part's first
  timestamp (how far into its journey the part reached the station), and `dwell_{station}` =
  last minus first timestamp at the station (0 for most parts; large values are rare).
Empty when the part skips the station (dwell empty too).

Absolute time (`t_min` itself) is deliberately NOT a feature: the test split lies in the
future, so a model keyed on absolute time cannot carry over.

Writes data/parquet/date_features.parquet.

Usage: uv run python scripts/make_date_features.py
"""

import re
import warnings

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.my_dirs import PARQUET

NAME = re.compile(r"L(\d+)_S(\d+)_D\d+$")


def main() -> None:
    pf = pq.ParquetFile(PARQUET / "train_date.parquet")
    cols = [c for c in pf.schema_arrow.names if c != "Id"]
    groups: dict[str, list[int]] = {}
    for j, c in enumerate(cols):
        line, st = NAME.match(c).groups()
        groups.setdefault(f"L{line}_S{st}", []).append(j)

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
    out.to_parquet(PARQUET / "date_features.parquet", index=False)
    print(f"{len(out):,} parts, {len(groups)} stations, {out.shape[1] - 1} feature columns")


if __name__ == "__main__":
    main()

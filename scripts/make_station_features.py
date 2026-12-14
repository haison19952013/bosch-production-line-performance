"""Per-station summaries (mean, min, max) of the numeric measurements.

Uses only the columns kept by scripts/select_columns.py (chosen on the train split). No
labels are used here; values are just summarised per part, so the table is the same whatever
the split. A station's summary is NaN when the part has no kept measurement there.

Writes data/parquet/station_features.parquet: Id plus `L{l}_S{s}_{mean,min,max}`.

Usage: uv run python scripts/make_station_features.py
"""

import re
import warnings

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.my_dirs import DOCS, PARQUET

NAME = re.compile(r"L(\d+)_S(\d+)_F\d+$")


def main() -> None:
    sel = pd.read_csv(DOCS / "selected_columns.csv")
    keep = sel.loc[sel.keep, "column"].tolist()
    groups: dict[str, list[int]] = {}
    for j, c in enumerate(keep):
        line, st = NAME.match(c).groups()
        groups.setdefault(f"L{line}_S{st}", []).append(j)

    pf = pq.ParquetFile(PARQUET / "train_numeric.parquet")
    ids, parts = [], []
    for b in pf.iter_batches(batch_size=20_000, columns=["Id", *keep]):
        df = b.to_pandas()
        x = df[keep].to_numpy(dtype="float32")
        cols = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices give NaN, as wanted
            for g, idx in groups.items():
                sub = x[:, idx]
                cols[f"{g}_mean"] = np.nanmean(sub, axis=1)
                cols[f"{g}_min"] = np.nanmin(sub, axis=1)
                cols[f"{g}_max"] = np.nanmax(sub, axis=1)
        ids.append(df["Id"].to_numpy())
        parts.append(pd.DataFrame(cols).astype("float32"))
    out = pd.concat(parts, ignore_index=True)
    out.insert(0, "Id", np.concatenate(ids))
    out.to_parquet(PARQUET / "station_features.parquet", index=False)
    print(f"{len(out):,} parts, {len(groups)} stations, {out.shape[1] - 1} feature columns")


if __name__ == "__main__":
    main()

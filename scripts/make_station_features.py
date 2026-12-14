"""Per-station summaries of the numeric measurements, raw and standardized.

Uses only the columns kept by scripts/select_columns.py (chosen on the train split). No
labels are used here; values are just summarised per part, so the table is the same whatever
the split. A station's summary is NaN when the part has no kept measurement there.

Two tables:
- station_features.parquet: mean, min, max of the raw values. Columns have different units,
  so these mix scales (the largest-valued column dominates max). Kept for comparison.
- station_features_z.parquet: first convert each column to a z-score with the mean and std
  from the TRAIN split (docs/data/selected_columns.csv), then mean, min, max of the z-scores and
  `out3` = number of the part's values at the station with |z| > 3 (0 if none or skipped).

Usage: uv run python scripts/make_station_features.py
"""

import re
import warnings

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.my_dirs import DOCS_DATA, PARQUET

NAME = re.compile(r"L(\d+)_S(\d+)_F\d+$")
Z_OUTLIER = 3.0


def summarize(x: np.ndarray, groups: dict[str, list[int]], with_outliers: bool) -> pd.DataFrame:
    cols = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices give NaN, as wanted
        for g, idx in groups.items():
            sub = x[:, idx]
            cols[f"{g}_mean"] = np.nanmean(sub, axis=1)
            cols[f"{g}_min"] = np.nanmin(sub, axis=1)
            cols[f"{g}_max"] = np.nanmax(sub, axis=1)
            if with_outliers:
                cols[f"{g}_out3"] = (np.abs(np.nan_to_num(sub)) > Z_OUTLIER).sum(axis=1)
    return pd.DataFrame(cols).astype("float32")


def main() -> None:
    sel = pd.read_csv(DOCS_DATA / "selected_columns.csv")
    kept = sel[sel.keep]
    keep = kept["column"].tolist()
    mean = kept.train_mean.to_numpy(dtype="float32")
    std = kept.train_std.to_numpy(dtype="float32")
    assert (std > 0).all(), "a kept column has zero std in train"
    groups: dict[str, list[int]] = {}
    for j, c in enumerate(keep):
        line, st = NAME.match(c).groups()
        groups.setdefault(f"L{line}_S{st}", []).append(j)

    pf = pq.ParquetFile(PARQUET / "train_numeric.parquet")
    ids, raw, zed = [], [], []
    for b in pf.iter_batches(batch_size=20_000, columns=["Id", *keep]):
        df = b.to_pandas()
        x = df[keep].to_numpy(dtype="float32")
        ids.append(df["Id"].to_numpy())
        raw.append(summarize(x, groups, with_outliers=False))
        zed.append(summarize((x - mean) / std, groups, with_outliers=True))
    all_ids = np.concatenate(ids)
    for name, parts in (("station_features", raw), ("station_features_z", zed)):
        out = pd.concat(parts, ignore_index=True)
        out.insert(0, "Id", all_ids)
        out.to_parquet(PARQUET / f"{name}.parquet", index=False)
        print(f"{name}: {len(out):,} parts, {out.shape[1] - 1} feature columns")


if __name__ == "__main__":
    main()

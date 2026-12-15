"""Choose numeric feature columns using the TRAIN split only.

Rule (decided on train, applied everywhere): keep a column if it is non-null for at least
`MIN_FILL` of train parts and is not constant in train. Writes docs/data/selected_columns.csv
(one row per numeric column with train fill, min, max, mean, std and keep flag). No labels are used.

Usage: uv run python scripts/features/select_columns.py
"""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.my_dirs import DOCS_DATA, PARQUET
from src.splits import TRAIN

MIN_FILL = 0.01


def main() -> None:
    split = pd.read_parquet(PARQUET / "split.parquet")
    is_train = split.set_index("Id")["split"].eq(TRAIN)
    pf = pq.ParquetFile(PARQUET / "train_numeric.parquet")
    feats = [c for c in pf.schema_arrow.names if c not in ("Id", "Response")]
    n = 0
    cnt = np.zeros(len(feats))
    lo = np.full(len(feats), np.inf)
    hi = np.full(len(feats), -np.inf)
    total = np.zeros(len(feats))
    total_sq = np.zeros(len(feats))
    for b in pf.iter_batches(batch_size=20_000):
        df = b.to_pandas()
        x = df.loc[is_train.reindex(df["Id"]).to_numpy(), feats].to_numpy(dtype="float64")
        n += len(x)
        cnt += (~np.isnan(x)).sum(axis=0)
        total += np.nansum(x, axis=0)
        total_sq += np.nansum(x * x, axis=0)
        with np.errstate(all="ignore"):
            lo = np.fmin(lo, np.nanmin(np.where(np.isnan(x), np.inf, x), axis=0))
            hi = np.fmax(hi, np.nanmax(np.where(np.isnan(x), -np.inf, x), axis=0))
    with np.errstate(all="ignore"):
        mean = total / cnt
        std = np.sqrt(np.maximum(total_sq / cnt - mean**2, 0))
    out = pd.DataFrame(
        {
            "column": feats,
            "train_fill": cnt / n,
            "train_min": lo,
            "train_max": hi,
            "train_mean": mean,
            "train_std": std,
        }
    )
    out["constant"] = (out.train_min == out.train_max) & (out.train_fill > 0)
    out["keep"] = (out.train_fill >= MIN_FILL) & ~out.constant
    out.to_csv(DOCS_DATA / "selected_columns.csv", index=False)
    print(f"train parts: {n:,}")
    print(f"columns: {len(out)}, kept: {out.keep.sum()}")
    print(
        f"under {MIN_FILL:.0%} fill: {(out.train_fill < MIN_FILL).sum()}, "
        f"constant: {out.constant.sum()}, empty: {(out.train_fill == 0).sum()}"
    )


if __name__ == "__main__":
    main()

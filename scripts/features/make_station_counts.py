"""Count non-null numeric measurements per part and per station.

Writes data/parquet/station_counts.parquet: Id, one column `cnt_L{line}_S{station}` per
station in the numeric file, and `cnt_total`. Uses no labels, so it carries no leakage risk
by itself. These counts describe the part's route; the logistic baseline uses them.

Usage: uv run python scripts/features/make_station_counts.py
"""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.features import STATION
from src.my_dirs import PARQUET

SRC = PARQUET / "train_numeric.parquet"
OUT = PARQUET / "station_counts.parquet"


def main() -> None:
    pf = pq.ParquetFile(SRC)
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
    out.to_parquet(OUT, index=False)
    print(f"wrote {OUT}: {len(out):,} parts, {len(stations)} stations")
    print(f"mean total count {out.cnt_total.mean():.1f} (profile said 183.1)")


if __name__ == "__main__":
    main()

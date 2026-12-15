"""Per-part timestamp summary and two checks that need the date file.

Writes data/parquet/train_date_summary.parquet (Id, t_min, t_max, n_dates) and prints:
  1. Does Id follow production time? (leakage risk 4)
  2. What are the parts with no numeric measurements? (week 1 profile follow-up)

Usage: uv run python scripts/data/check_date.py
"""

import warnings

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.my_dirs import PARQUET

DATE = (PARQUET / "train_date.parquet").as_posix()
NUMERIC = (PARQUET / "train_numeric.parquet").as_posix()
SUMMARY = PARQUET / "train_date_summary.parquet"


def build_summary() -> pd.DataFrame:
    # Batches in numpy: a 1,156-term SQL expression is unsafe in DuckDB.
    pf = pq.ParquetFile(DATE)
    parts = []
    for b in pf.iter_batches(batch_size=20_000):
        df = b.to_pandas()
        ids = df.pop("Id").to_numpy()
        v = df.to_numpy(dtype="float64")
        n = (~np.isnan(v)).sum(axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows give NaN, as intended
            lo, hi = np.nanmin(v, axis=1), np.nanmax(v, axis=1)
        parts.append(pd.DataFrame({"Id": ids, "t_min": lo, "t_max": hi, "n_dates": n}))
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(SUMMARY)
    return out


def main() -> None:
    s = build_summary()
    print(f"parts={len(s):,}  with no timestamp at all={(s.n_dates == 0).sum():,}")
    print(
        f"t_min range {s.t_min.min():.2f}..{s.t_min.max():.2f}; "
        f"time on line (t_max-t_min) median {(s.t_max - s.t_min).median():.2f}"
    )

    # 1. Id vs time
    t = s.dropna(subset=["t_min"]).sort_values("Id")
    rho = t.Id.rank().corr(t.t_min.rank())
    step_up = (t.t_min.diff().dropna() >= 0).mean()
    print(
        f"\n[Id vs time] Spearman(Id, t_min)={rho:.3f}; "
        f"share of consecutive Ids whose t_min does not go back={step_up:.1%}"
    )
    dec = t.assign(d=pd.qcut(t.Id, 10, labels=False)).groupby("d").t_min.agg(["mean", "std"])
    print(dec.round(1).T.to_string())

    # 2. Parts with no numeric measurements
    con = duckdb.connect()
    cols = [r[0] for r in con.sql(f"describe select * from '{NUMERIC}'").fetchall()]
    feats = [c for c in cols if c not in ("Id", "Response")]
    pf = pq.ParquetFile(NUMERIC)
    ids, counts, resp = [], [], []
    for b in pf.iter_batches(batch_size=20_000):
        df = b.to_pandas()
        resp.append(df.pop("Response").to_numpy())
        ids.append(df.pop("Id").to_numpy())
        counts.append((~np.isnan(df[feats].to_numpy())).sum(axis=1))
    n = pd.DataFrame(
        {
            "Id": np.concatenate(ids),
            "n_num": np.concatenate(counts),
            "Response": np.concatenate(resp),
        }
    ).merge(s, on="Id")
    empty = n[n.n_num == 0]
    print(
        f"\n[no numeric] parts={len(empty):,} ({len(empty) / len(n):.2%}); "
        f"failure rate={empty.Response.mean():.3%} vs {n.Response.mean():.3%} overall; "
        f"with some timestamp={(empty.n_dates > 0).sum():,}"
    )
    print("failure rate by number of numeric measurements (bins):")
    bins = pd.cut(n.n_num, [-1, 0, 50, 100, 150, 200, 250, 400])
    print(n.groupby(bins, observed=True).Response.agg(["size", "mean"]).round(4).to_string())


if __name__ == "__main__":
    main()

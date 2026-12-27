"""Made-up parts shaped like the Bosch files, so the whole pipeline can run without the real data.

The column names and how often each is filled come from docs/data/selected_columns.csv; every value,
code, time and label is random. One pattern is planted: parts that visit L3_S32 and skip L3_S33 fail
far more often, so a working pipeline must find them. Results on this data say nothing about Bosch.

Usage (Git Bash):
    uv run python src/synthetic.py --out <new folder>
    export BOSCH_DATA=<new folder>    # every command below now uses that folder
    uv run python src/build.py --only split,station_counts
    uv run python src/manifest.py --write
    uv run python src/train.py    # saves in <new folder>/models
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.stations import group_by_station
from src.my_dirs import DOCS_DATA

ROUTE_SHARE, ROUTE_FAILS, OTHERS_FAIL = 0.04, 0.40, 0.01
S32, S33 = "L3_S32", "L3_S33"


def make_parts(n: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Numeric table with ``Response``, categorical table and time table for ``n`` parts."""
    rng = np.random.default_rng(seed)
    columns = pd.read_csv(DOCS_DATA / "selected_columns.csv")
    names, fill = columns.column.tolist(), columns.train_fill.to_numpy()
    ids = np.sort(rng.choice(np.arange(1, 3 * n), n, replace=False))

    route = rng.random(n) < ROUTE_SHARE
    visits = {}
    x = np.full((n, len(names)), np.nan)
    for station, at in group_by_station(names).items():
        share = fill[at].max()
        if station == S32:
            visits[station] = route | (rng.random(n) < ROUTE_SHARE)
        elif station == S33:
            visits[station] = ~route
        else:
            visits[station] = rng.random(n) < share
        filled = visits[station][:, None] & (rng.random((n, len(at))) < fill[at] / share)
        filled[:, 0] = visits[station]  # a visited station always has a measurement
        x[:, at] = np.where(filled, rng.normal(0, 0.1, (n, len(at))).round(3), np.nan)
    failed = rng.random(n) < np.where(route, ROUTE_FAILS, OTHERS_FAIL)

    numeric = pd.DataFrame(x, columns=names)
    numeric.insert(0, "Id", ids)
    numeric["Response"] = failed.astype("int8")
    categorical = pd.DataFrame(
        {
            "Id": ids,
            "L0_S1_F25": np.where(visits["L0_S1"], "T1", None),  # one value: the model must drop it
            "L3_S32_F3854": np.where(visits[S32], rng.choice(["T2", "T8"], n), None),
        }
    )
    start = (rng.random(n) * 1700).round(2)
    start[rng.random(n) < 0.001] = np.nan  # a few parts have no timestamp
    times = pd.DataFrame({"Id": ids, "t_min": start, "t_max": start + rng.exponential(10, n)})
    return numeric, categorical, times


def write_data(out: Path, n_train: int, n_new: int, seed: int = 0) -> Path:
    """Write the Parquet files to ``out/parquet``, which must not exist yet."""
    folder = out / "parquet"
    if folder.exists():
        raise FileExistsError(f"{folder} exists; made-up data never replaces other data")
    folder.mkdir(parents=True)
    numeric, categorical, times = make_parts(n_train, seed)
    numeric.to_parquet(folder / "train_numeric.parquet", index=False)
    categorical.to_parquet(folder / "train_categorical.parquet", index=False)
    times.to_parquet(folder / "train_date_summary.parquet", index=False)
    numeric, categorical, _ = make_parts(n_new, seed + 1)
    labels = numeric[["Id", "Response"]]  # the real test parts have none; here to check the scores
    labels.to_parquet(folder / "test_labels.parquet", index=False)
    numeric.drop(columns="Response").to_parquet(folder / "test_numeric.parquet", index=False)
    categorical.to_parquet(folder / "test_categorical.parquet", index=False)
    return folder


def main() -> None:
    ap = argparse.ArgumentParser(prog="python src/synthetic.py", description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="new data folder")
    ap.add_argument("--train-parts", type=int, default=15_000)
    ap.add_argument("--new-parts", type=int, default=10_000)
    args = ap.parse_args()
    print(f"wrote {write_data(args.out, args.train_parts, args.new_parts)}")


if __name__ == "__main__":
    main()

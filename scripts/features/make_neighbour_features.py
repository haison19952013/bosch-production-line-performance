"""Neighbour-in-time features for every part (a benchmark, never the working model).

No label is used. Three variants of `src.research.neighbours.neighbour_features`, with their columns
prefixed:
- `nb_lab_*`: the population is the labelled parts only;
- `nb_full_*`: the population is the labelled parts plus the unlabelled Kaggle test parts
  (they fill the gaps in the Id sequence); includes `strict_gap_next`;
- `nb_shuf_*`: the control: the same as `nb_full_*` after permuting the Ids among parts that
  share a start time, so only group size and timing remain.

Read docs/data/leakage_risks.md risk 11 before using these.

Writes data/parquet/neighbour_features.parquet (one row per labelled part, all variants) and
data/parquet/test_neighbour_features.parquet (one row per Kaggle test part, `nb_full_*` only,
for the submission benchmark).

Usage: uv run python scripts/features/make_neighbour_features.py
"""

import pandas as pd

from src.my_dirs import PARQUET
from src.research.neighbours import FEATURES, neighbour_features, shuffle_ids_within_start_time

SEED = 0


def main() -> None:
    lab = pd.read_parquet(PARQUET / "train_date_summary.parquet", columns=["Id", "t_min", "t_max"])
    kag = pd.read_parquet(PARQUET / "test_date_summary.parquet", columns=["Id", "t_min", "t_max"])
    assert not set(lab.Id) & set(kag.Id), "labelled and Kaggle test Ids overlap"
    full = pd.concat([lab, kag], ignore_index=True)
    n_lab = len(lab)

    nb_full = neighbour_features(full)
    out = pd.DataFrame({"Id": lab.Id.to_numpy()})
    variants = {
        "lab": (neighbour_features(lab), list(FEATURES[:-1])),
        "full": (nb_full.iloc[:n_lab], list(FEATURES)),
        "shuf": (
            neighbour_features(shuffle_ids_within_start_time(full, SEED)).iloc[:n_lab],
            list(FEATURES[:-1]),
        ),
    }
    for name, (f, cols) in variants.items():
        for c in cols:
            out[f"nb_{name}_{c}"] = f[c].to_numpy().astype("float32")
    out.to_parquet(PARQUET / "neighbour_features.parquet", index=False)
    print(f"{len(out):,} labelled parts, {out.shape[1] - 1} columns")

    test = pd.DataFrame({"Id": kag.Id.to_numpy()})
    for c in FEATURES:
        test[f"nb_full_{c}"] = nb_full[c].iloc[n_lab:].to_numpy().astype("float32")
    test.to_parquet(PARQUET / "test_neighbour_features.parquet", index=False)
    print(f"{len(test):,} Kaggle test parts")


if __name__ == "__main__":
    main()

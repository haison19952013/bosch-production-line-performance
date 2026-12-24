"""Scoring the unlabelled Kaggle test parts: the parts to fit on, their features, checked files."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.features import add_route_flag, load_category_codes
from src.my_dirs import PARQUET
from src.splits import Fold, assert_no_test


def pool_positions(tl: pd.DataFrame) -> np.ndarray:
    """Row positions of the train and valid parts that have a timestamp."""
    in_pool = tl.split.isin(["train", "valid"]) & tl.t_min.notna()
    pos = np.flatnonzero(in_pool.to_numpy())
    assert_no_test(tl.split.to_numpy()[pos])
    return pos


def random_fold(tl: pd.DataFrame, k: int, n: int = 4) -> Fold:
    """Random fold ``k`` of ``n`` over the pool, a guide to a Kaggle score and to nothing else.

    Kaggle's test parts are interleaved in time with the training parts, so a random split looks
    more like them than the rolling folds do.
    """
    pos = pool_positions(tl)
    part = np.random.default_rng(0).permutation(len(pos)) % n
    return Fold(f"random {k + 1}", 0, 0, 0, pos[part != k], pos[part == k])


def test_part_features(
    cols: list[str], levels: dict[str, list], batch_size: int = 200_000
) -> Iterator[tuple[np.ndarray, pd.DataFrame]]:
    """Ids and the columns of S for the Kaggle test parts, one batch at a time."""
    counts = add_route_flag(
        pd.read_parquet(PARQUET / "test_station_counts.parquet").set_index("Id")
    )
    numeric = pq.ParquetFile(PARQUET / "test_numeric.parquet")
    for batch in numeric.iter_batches(batch_size=batch_size, columns=["Id", *cols]):
        df = batch.to_pandas().sort_values("Id")  # load_category_codes returns Id order
        ids = df.Id.to_numpy()
        x = counts.loc[ids].reset_index(drop=True)
        x = x.join(df[cols].astype("float32").reset_index(drop=True))
        cat = load_category_codes(ids, levels, path=PARQUET / "test_categorical.parquet")
        yield ids, pd.concat([x, cat], axis=1)


test_part_features.__test__ = False  # not a pytest test


def write_submission(flags: pd.Series, sample_ids: pd.Series, path: Path) -> pd.DataFrame:
    """Write ``Id,Response`` in the order of the sample file, read it back and check it.

    ``flags`` is true or false per Id. Stops when an Id is missing, extra or repeated.
    """
    if not flags.index.is_unique or set(flags.index) != set(sample_ids):
        raise ValueError("the Ids differ from the sample submission")
    out = pd.DataFrame(
        {
            "Id": sample_ids.to_numpy(),
            "Response": flags.loc[sample_ids.to_numpy()].to_numpy().astype("int8"),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    back = pd.read_csv(path)
    if list(back.columns) != ["Id", "Response"] or (back.to_numpy() != out.to_numpy()).any():
        raise ValueError(f"{path.name} does not read back as written")
    return back

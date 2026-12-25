"""Time-ordered train / validation / test split, and rolling-origin folds.

Parts are ordered by the timestamp of their first measurement (``t_min``), never by ``Id``
(``Id`` is not in production order). Earlier parts train, later parts test.

``rolling_folds`` makes the folds that every model choice is judged on since 2026-12-20 (test
was viewed in earlier reports, see docs/roadmap.md): an expanding training window and a later
evaluation block, over train and valid only. ``assert_no_test`` guards fitting and selection
code against test parts.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.my_dirs import PARQUET

TRAIN, VALID, TEST, EXCLUDED = "train", "valid", "test", "excluded"
FOLD_ORIGINS = (0.40, 0.55, 0.70, 0.85)  # quantiles of t_min where evaluation blocks start
FOLD_WIDTH = 0.15  # share of the parts in each evaluation block


class TestSplitUsedError(ValueError):
    """A part from the test split reached fitting or selection code."""

    __test__ = False  # not a pytest test class


def assert_no_test(split_labels) -> None:
    """Raise ``TestSplitUsedError`` if any label is ``test``; call it on the parts you fit on."""
    n = int((np.asarray(split_labels) == TEST).sum())
    if n:
        raise TestSplitUsedError(f"{n:,} test-split parts reached fitting or selection code")


@dataclass(frozen=True)
class Fold:
    """One rolling-origin fold; ``train`` and ``evaluate`` are row positions in the input frame.

    ``origin`` and ``end`` are ``t_min`` values: the evaluation block holds the parts with
    ``origin < t_min <= end``. A training part has ``t_min <= origin`` and ``t_max`` earlier than
    ``origin - delay``, so its label exists before the block starts.
    """

    name: str
    origin: float
    end: float
    delay: float
    train: np.ndarray
    evaluate: np.ndarray


def load_timeline() -> pd.DataFrame:
    """Id, Response, t_min, t_max and split for every part, ordered by Id."""
    split = pd.read_parquet(PARQUET / "split.parquet")
    t = pd.read_parquet(PARQUET / "train_date_summary.parquet", columns=["Id", "t_max"])
    return split.merge(t, on="Id", how="left").sort_values("Id").reset_index(drop=True)


def pool_positions(tl: pd.DataFrame) -> np.ndarray:
    """Row positions of the train and valid parts that have a timestamp."""
    in_pool = tl.split.isin(["train", "valid"]) & tl.t_min.notna()
    pos = np.flatnonzero(in_pool.to_numpy())
    assert_no_test(tl.split.to_numpy()[pos])
    return pos


def rolling_folds(
    parts: pd.DataFrame,
    origins: tuple[float, ...] = FOLD_ORIGINS,
    width: float = FOLD_WIDTH,
    delay: float | None = None,
) -> list[Fold]:
    """Expanding-window folds over the train and valid parts (test and excluded are never used).

    ``parts`` needs ``t_min``, ``t_max`` and ``split``. Block k starts at the ``origins[k]``
    quantile of ``t_min`` (over train and valid parts) and ends ``width`` of the parts later.
    Boundaries are ``t_min`` values compared with ``<=`` and ``>``, so parts that share a
    ``t_min`` are always on the same side. ``delay`` defaults to the median time a part spends on
    the line (``t_max - t_min``).
    """
    if max(origins) + width > 1 + 1e-9:
        raise ValueError("the last block would run past the end of the data")
    in_scope = parts.split.isin([TRAIN, VALID]).to_numpy() & parts.t_min.notna().to_numpy()
    t_min = parts.t_min.to_numpy(dtype="float64")
    t_max = parts.t_max.to_numpy(dtype="float64")
    known = in_scope & ~np.isnan(t_max)
    if delay is None:
        delay = float(np.median(t_max[known] - t_min[known]))
    pop = pd.Series(t_min[in_scope])
    folds = []
    for k, q in enumerate(origins):
        origin, end = float(pop.quantile(q)), float(pop.quantile(min(q + width, 1.0)))
        evaluate = np.flatnonzero(in_scope & (t_min > origin) & (t_min <= end))
        train = np.flatnonzero(known & (t_min <= origin) & (t_max < origin - delay))
        folds.append(Fold(f"fold {k + 1}", origin, end, delay, train, evaluate))
    return folds


def inner_time_split(
    t_min: np.ndarray, t_max: np.ndarray, delay: float, share: float = 0.15
) -> tuple[np.ndarray, np.ndarray]:
    """Row positions of an earlier fitting part and the latest ``share`` of the rows.

    For early stopping inside a fold's training parts. The same purge as ``rolling_folds``: a
    fitting row needs ``t_max`` earlier than the slice start minus ``delay``.
    """
    t_min, t_max = np.asarray(t_min, dtype="float64"), np.asarray(t_max, dtype="float64")
    cut = float(np.quantile(t_min, 1 - share))
    return np.flatnonzero((t_min <= cut) & (t_max < cut - delay)), np.flatnonzero(t_min > cut)


def assign_time_split(t_min: pd.Series, train: float = 0.6, valid: float = 0.2) -> pd.Series:
    """Label each part train, valid or test by where its ``t_min`` falls in time.

    The boundaries are quantiles of ``t_min`` over parts that have one, so the shares are
    approximate when many parts share a timestamp (ties stay on the earlier side). Parts
    with no timestamp cannot be placed in time and are labelled ``excluded``.
    """
    if not (0 < train and 0 <= valid and train + valid < 1):
        raise ValueError("need train > 0 and train + valid < 1")
    known = t_min.dropna()
    b_train, b_valid = known.quantile(train), known.quantile(train + valid)
    label = np.select(
        [t_min.isna(), t_min <= b_train, t_min <= b_valid],
        [EXCLUDED, TRAIN, VALID],
        default=TEST,
    )
    return pd.Series(label, index=t_min.index, name="split")

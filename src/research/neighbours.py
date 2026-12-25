"""Neighbour-in-time features from the `Id` and the start time (a labelled benchmark only).

WARNING: these features use the `Id` of the parts around a part. Close-`Id` neighbours with the
same start time are copies of the same part's record (docs/data/leakage_risks.md, risk 11), so a
model built on them is `dataset_conditional`: valid only if such a copy exists at the moment of
scoring, which the data shows it does not for a large share of copies. They never enter the
working model; they exist to measure how much a Kaggle-style score depends on them, and to show
how a random split inflates it.

No label is used here. Parts are ordered by ``(t_min, Id)``; a part's neighbours are the parts
next to it in that order.
"""

import numpy as np
import pandas as pd

FEATURES = ("gap_next", "gap_prev", "dt_next", "group_size", "rank_in_group", "strict_gap_next")


def neighbour_features(pop: pd.DataFrame) -> pd.DataFrame:
    """Neighbour features for every part in ``pop`` (columns ``Id``, ``t_min``, ``t_max``).

    - ``gap_next`` / ``gap_prev``: ``Id`` difference to the next / previous part in
      ``(t_min, Id)`` order;
    - ``dt_next``: ``t_min`` difference to the next part (0 for parts that start together);
    - ``group_size`` / ``rank_in_group``: parts that share this part's ``t_min``, and its
      position among them by ``Id``;
    - ``strict_gap_next``: ``gap_next``, but missing when the next part has timestamps after this
      part's last one (``t_max`` larger), the variant that drops the provably-late copies.

    Parts without a ``t_min`` get missing values. The result has the index of ``pop`` and does
    not depend on its row order.
    """
    out = pd.DataFrame(np.nan, index=pop.index, columns=list(FEATURES), dtype="float64")
    ok = pop.t_min.notna().to_numpy()
    sub = pop[ok]
    order = np.lexsort((sub.Id.to_numpy(), sub.t_min.to_numpy()))
    ids = sub.Id.to_numpy(dtype="float64")[order]
    t0 = sub.t_min.to_numpy(dtype="float64")[order]
    t1 = sub.t_max.to_numpy(dtype="float64")[order]
    gap_next = np.append(ids[1:] - ids[:-1], np.nan)
    f = pd.DataFrame(
        {
            "gap_next": gap_next,
            "gap_prev": np.insert(ids[1:] - ids[:-1], 0, np.nan),
            "dt_next": np.append(t0[1:] - t0[:-1], np.nan),
        }
    )
    grp = pd.Series(t0).groupby(t0)
    f["group_size"] = grp.transform("size").to_numpy()
    f["rank_in_group"] = grp.cumcount().to_numpy()
    next_late = np.append(t1[1:] > t1[:-1], True)
    f["strict_gap_next"] = np.where(next_late, np.nan, gap_next)
    back = np.empty(len(order), dtype=int)
    back[order] = np.arange(len(order))  # position in the sorted order of each row of ``sub``
    out.loc[ok, list(FEATURES)] = f.to_numpy()[back]
    return out


def shuffle_ids_within_start_time(pop: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Copy of ``pop`` with the ``Id`` values permuted among parts that share a ``t_min``.

    The control for the neighbour signal: if it disappears after this shuffle, it came from the
    ``Id`` adjacency and not from group size or timing.
    """
    out = pop.copy()
    ok = pop.t_min.notna().to_numpy()
    sub = pop[ok]
    rng = np.random.default_rng(seed)
    by_random = np.lexsort((rng.random(len(sub)), sub.t_min.to_numpy()))
    by_id = np.lexsort((sub.Id.to_numpy(), sub.t_min.to_numpy()))
    new = np.empty(len(sub), dtype=sub.Id.dtype)
    new[by_random] = sub.Id.to_numpy()[by_id]  # same groups, same Ids, new owners
    out.loc[ok, "Id"] = new
    return out


def nb_columns(variant: str) -> list[str]:
    """Columns of ``neighbour_features.parquet`` for a variant: ``lab``, ``full`` or ``shuf``."""
    cols = [f"nb_{variant}_{c}" for c in FEATURES[:-1]]
    return [*cols, "nb_full_strict_gap_next"] if variant == "full" else cols


MAX_ID_GAP = 3  # same definition of a close pair as docs/results/neighbour_copies.md


def copy_flags(pop: pd.DataFrame) -> pd.DataFrame:
    """``is_repeat`` (an earlier record of the part exists) and ``has_repeat`` (a later one does).

    ``pop`` needs ``Id``, ``t_min`` and ``t_max``; index and row order are kept. Two records are a
    pair if they are next to each other in ``(t_min, Id)`` order, share ``t_min`` and their ``Id``
    differs by at most ``MAX_ID_GAP``.
    """
    f = neighbour_features(pop)
    return pd.DataFrame(
        {
            "is_repeat": (f.gap_prev <= MAX_ID_GAP) & (f.rank_in_group > 0),
            "has_repeat": (f.gap_next <= MAX_ID_GAP) & (f.dt_next == 0),
        }
    )

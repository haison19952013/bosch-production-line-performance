"""Feature importance of boosted trees: permutation, grouping by station, and stability.

Permutation importance on 767 columns is slow when every shuffle re-scores the whole model. A
shuffled column only changes the trees that split on it and the rows whose value changed, so
``TreeEvaluator`` re-runs just those. Its output is checked against XGBoost in the tests.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

import numpy as np
import pandas as pd
import xgboost as xgb

from src.features import station_of

TOTAL_GROUP = "all stations (total count)"
FLAG_GROUP = "route flag"  # built from L3_S32 and L3_S33, so it belongs to no single station


def column_group(column: str) -> tuple[str, str]:
    """(station, family) of a working-model column.

    ``cnt_L3_S32`` -> ``("L3_S32", "count")``, ``cat_L3_S32_F3854`` -> ``("L3_S32",
    "categorical")``, ``L3_S32_F3850`` -> ``("L3_S32", "raw")``. The route flag combines two
    stations and ``cnt_total`` covers all of them, so each is its own group.
    """
    if column == "route_flag":
        return FLAG_GROUP, "flag"
    if column == "cnt_total":
        return TOTAL_GROUP, "count"
    if column.startswith("cnt_"):
        return column.removeprefix("cnt_"), "count"
    if column.startswith("cat_"):
        return station_of(column.removeprefix("cat_")), "categorical"
    return station_of(column), "raw"


class TreeEvaluator:
    """Margin of single trees of a booster, for chosen rows, with replaced columns.

    ``x`` is a float32 matrix in the booster's column order, categorical columns as integer codes
    and NaN for missing.
    """

    def __init__(self, booster: xgb.Booster, x: np.ndarray):
        self.x = np.asfortranarray(x, dtype="float32")  # one column at a time is read
        model = json.loads(booster.save_raw("json"))
        self.trees = [
            self._parse(t) for t in model["learner"]["gradient_booster"]["model"]["trees"]
        ]
        self.trees_using: dict[int, list[int]] = {}
        for i, t in enumerate(self.trees):
            for f in {int(f) for f, left in zip(t["feature"], t["left"], strict=True) if left >= 0}:
                self.trees_using.setdefault(f, []).append(i)
        every = np.arange(len(self.x))
        self.original = [self.tree_margin(i, every, {}) for i in range(len(self.trees))]

    @staticmethod
    def _parse(t: dict) -> dict:
        cats = {
            node: np.asarray(t["categories"][start : start + size], dtype="float32")
            for node, start, size in zip(
                t["categories_nodes"], t["categories_segments"], t["categories_sizes"], strict=True
            )
        }
        return {
            "left": t["left_children"],
            "right": t["right_children"],
            "feature": t["split_indices"],
            "value": np.asarray(t["split_conditions"], dtype="float32"),
            "default_left": t["default_left"],
            "cats": cats,
        }

    def tree_margin(self, i: int, rows: np.ndarray, replaced: dict[int, np.ndarray]) -> np.ndarray:
        """Leaf values of tree ``i`` for ``rows``; ``replaced``: column position to new values."""
        t = self.trees[i]
        out = np.empty(len(rows), dtype="float32")
        stack = [(0, np.arange(len(rows)))]
        while stack:
            node, pos = stack.pop()
            if t["left"][node] < 0:
                out[pos] = t["value"][node]
                continue
            f = t["feature"][node]
            v = replaced[f][rows[pos]] if f in replaced else self.x[rows[pos], f]
            if node in t["cats"]:  # the listed categories go right
                left = ~np.isin(v, t["cats"][node])
            else:
                left = v < t["value"][node]
            left = np.where(np.isnan(v), bool(t["default_left"][node]), left)
            stack += [(t["left"][node], pos[left]), (t["right"][node], pos[~left])]
        return out

    def margin_change(self, replaced: dict[int, np.ndarray]) -> np.ndarray:
        """Change of the total margin of every row when the columns take the ``replaced`` values."""
        changed = np.zeros(len(self.x), dtype=bool)
        for f, new in replaced.items():
            old = self.x[:, f]
            changed |= (old != new) & ~(np.isnan(old) & np.isnan(new))
        rows = np.flatnonzero(changed)
        delta = np.zeros(len(self.x))
        for i in sorted({i for f in replaced for i in self.trees_using.get(f, [])}):
            delta[rows] += self.tree_margin(i, rows, replaced)
            delta[rows] -= self.original[i][rows]
        return delta


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    """PR-AUC, equal to scikit-learn's ``average_precision_score`` (ties included) but faster.

    Only the failures are sorted: with few of them, counting the rows at or above each failure's
    score is cheaper than sorting every row.
    """
    pos = np.sort(score[y == 1])
    counts = np.bincount(np.searchsorted(pos, score, side="right"), minlength=len(pos) + 1)
    at_or_above = np.cumsum(counts[::-1])[::-1][1:]
    failures_at_or_above = len(pos) - np.searchsorted(pos, pos, side="left")
    return float(np.mean(failures_at_or_above / at_or_above))


def _sigmoid(m: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-m))


def permutation_drop(
    evaluators: list[TreeEvaluator],
    margins: list[np.ndarray],
    y: np.ndarray,
    groups: dict[str, list[int]],
    repeats: int = 3,
    seed: int = 0,
    threads: int = 4,
) -> pd.DataFrame:
    """Drop in PR-AUC per group when its columns are shuffled.

    ``margins`` are the models' margins on the evaluation rows. Column ``drop`` is for the average
    probability of the models, mean of ``repeats`` shuffles; ``model_0``, ``model_1``, ... are for
    the single models, first shuffle only. The columns of a group are shuffled with one shared row
    order, so the relations inside the group stay and only the link to the label and to the other
    columns breaks. A group no tree uses gets exactly 0.
    """
    probs = [_sigmoid(m) for m in margins]
    base = average_precision(y, np.mean(probs, axis=0))
    base_single = np.array([average_precision(y, p) for p in probs])
    orders = [np.random.default_rng((seed, r)).permutation(len(y)) for r in range(repeats)]

    def one(cols: list[int]) -> np.ndarray:
        used = [f for f in cols if any(f in e.trees_using for e in evaluators)]
        if not used:
            return np.zeros(1 + len(evaluators))
        drops, single = [], None
        for order in orders:
            new = {f: evaluators[0].x[order, f] for f in used}
            shifted = [
                _sigmoid(m + e.margin_change(new)) for e, m in zip(evaluators, margins, strict=True)
            ]
            drops.append(base - average_precision(y, np.mean(shifted, axis=0)))
            if single is None:
                single = base_single - [average_precision(y, p) for p in shifted]
        return np.array([np.mean(drops), *single])

    with ThreadPoolExecutor(threads) as pool:  # numpy releases the lock in the heavy steps
        rows = list(pool.map(one, groups.values()))
    names = ["drop", *(f"model_{i}" for i in range(len(evaluators)))]
    return pd.DataFrame(rows, index=list(groups), columns=names)


def top(values: pd.Series, k: int) -> list[str]:
    """Names of the ``k`` largest positive values, ties broken by name."""
    v = values[values > 0].sort_index().sort_values(ascending=False, kind="stable")
    return v.index[:k].tolist()


def survivors(tops: list[list[str]]) -> list[str]:
    """Names present in every top list, in the order of the first one."""
    return [c for c in tops[0] if all(c in t for t in tops[1:])]


def mean_overlap(tops: list[list[str]]) -> float:
    """Mean number of names shared by two of the lists."""
    return float(np.mean([len(set(a) & set(b)) for a, b in combinations(tops, 2)]))

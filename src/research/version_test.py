"""Test versions of S by the rule of week 7.7: choose inside the training parts, then test once.

1. ``inner_data`` gives the training parts of a fold, cut in time: the last 15% are for choosing.
   ``choose`` picks the version with the highest mean PR-AUC over the four folds.
2. If that is not S itself, ``blocks_report`` compares it with S on the four evaluation blocks. It
   replaces S if the 95% paired interval of pooled PR-AUC is above 0, it is not worse in at least 3
   of 4 blocks, and recall at 3% alerts does not fall.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.features.tables import keep_part_sql, load_ids
from src.model.working_model import POOL_PCT, category_candidates, fit, load_training
from src.my_dirs import PARQUET
from src.research.comparison import Comparison, same_parts
from src.research.fold_models import SCORES
from src.research.reporting import md_table
from src.splits import assert_no_test, inner_time_split, load_timeline, rolling_folds


@dataclass
class InnerData:
    """Training parts of a fold with the columns of S; every failure and 30% of the passes."""

    x: pd.DataFrame
    y: np.ndarray
    ids: np.ndarray
    start: np.ndarray  # time of the first measurement; copies of a part share it
    early: np.ndarray  # row positions to fit on
    late: np.ndarray  # row positions to choose on, the last 15%

    def score(self, x: pd.DataFrame) -> float:
        """PR-AUC on the late parts of a model with the settings of S fitted on the early ones."""
        y = self.y
        p = fit(x.iloc[self.early].reset_index(drop=True), y[self.early]).predict(x.iloc[self.late])
        weight = np.where(y[self.late] == 1, 1.0, 100 / POOL_PCT)  # passes up to their real number
        return float(average_precision_score(y[self.late], p, sample_weight=weight))


def inner_data(k: int) -> InnerData:
    tl = load_timeline()
    fold = rolling_folds(tl)[k]
    assert_no_test(tl.split.to_numpy()[fold.train])
    train_ids = tl.Id.to_numpy()[fold.train]
    x, y, _ = load_training(train_ids, category_candidates(tl))
    ids = load_ids(keep_part_sql(POOL_PCT, "n"), train_ids)
    when = tl.set_index("Id").loc[ids]
    start = when.t_min.to_numpy()
    early, late = inner_time_split(start, when.t_max.to_numpy(), fold.delay)
    return InnerData(x, y, ids, start, early, late)


def choose(folds: list[dict[str, float]]) -> tuple[pd.DataFrame, str]:
    """Table of the PR-AUC per version and fold, and the version with the highest mean."""
    mean = {n: float(np.mean([f[n] for f in folds])) for n in folds[0]}
    best = max(mean, key=mean.get)
    table = pd.DataFrame(
        {
            "version": n,
            **{f"fold {i + 1}": f"{f[n]:.4f}" for i, f in enumerate(folds)},
            "mean PR-AUC": f"{m:.4f}",
            "against S": "" if n == "S" else f"{m - mean['S']:+.4f}",
            "": "**highest**" if n == best else "",
        }
        for n, m in mean.items()
    )
    return table, best


def blocks_report(df: pd.DataFrame, name: str) -> list[str]:
    """Report lines for version ``name``; ``df`` has Id, fold, Response and its probability p."""
    old = pd.read_parquet(PARQUET / SCORES)
    same_parts(df, old)
    t = load_timeline().set_index("Id").t_min.loc[df.Id].to_numpy()
    c = Comparison(df.assign(s=old.p.to_numpy()), {"S": "s", name: "p"}, t)
    low, _ = c.parts_interval(name, "S")
    blocks, recall = c.not_worse(name, "S"), c.recall3[name] - c.recall3["S"]
    ok = [low > 0, blocks >= 3, recall >= 0]
    checks = pd.DataFrame(
        {
            "condition": [
                "95% interval of the PR-AUC difference is above 0",
                "not worse in at least 3 of 4 blocks",
                "recall at 3% alerts does not fall",
            ],
            "found": [f"starts at {low:+.4f}", f"{blocks} of 4", f"{recall:+.4f}"],
            "met": ["yes" if v else "**no**" for v in ok],
        }
    )
    return [
        "## The chosen version on the four evaluation blocks",
        "",
        md_table(c.table()),
        "",
        md_table(pd.DataFrame([c.gap(name, "S")])),
        "",
        md_table(checks),
        "",
        f"**By the rule: {'the new version replaces S' if all(ok) else 'S stays'}.**",
    ]

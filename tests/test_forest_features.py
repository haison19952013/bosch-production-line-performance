import numpy as np
import pandas as pd

from src.research import forest_features
from src.research.forest_features import forest_columns


def test_scores_come_from_forests_that_did_not_see_the_part(monkeypatch):
    seen = []

    def spy(train, y, new, jobs):
        seen.append((set(train.index), set(new.index)))
        return pd.DataFrame({"s": np.zeros(len(new))}, index=new.index)

    monkeypatch.setattr(forest_features, "_scores", spy)
    start = np.repeat(np.arange(50), 2)  # pairs of copies
    x = pd.DataFrame({"a": np.arange(100.0)})
    own, new = forest_columns(x, np.zeros(100), start, x.iloc[:7])
    assert len(own) == 100 and len(new) == 7
    assert set().union(*(b for _, b in seen[:5])) == set(range(100))
    for train, scored in seen[:5]:
        assert not {start[i] for i in train} & {start[i] for i in scored}


def test_the_gap_separates_failures_that_differ_from_passes():
    rng = np.random.default_rng(0)
    y = (rng.random(4_000) < 0.1).astype(int)
    x = pd.DataFrame(rng.normal(size=(4_000, 3)) + 3 * y[:, None], columns=["a", "b", "cnt_x"])
    x.loc[rng.random(4_000) < 0.3, "a"] = np.nan
    own, new = forest_columns(x, y, np.arange(4_000), x.iloc[:500], jobs=1)
    assert own.notna().all(axis=None) and new.notna().all(axis=None)
    assert own.forest_gap_all[y == 1].mean() > own.forest_gap_all[y == 0].mean() + 0.05

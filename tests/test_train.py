import numpy as np
import pandas as pd
import pytest

from src import train
from src.splits import TestSplitUsedError


@pytest.fixture
def timeline():
    n = 1_000
    t = np.arange(n, dtype="float64")
    split = np.select([t < 600, t < 800], ["train", "valid"], "test")
    return pd.DataFrame({"Id": range(n), "split": split, "t_min": t, "t_max": t + 1})


def test_windows_hold_no_test_part_and_folds_grow(timeline):
    full = train.window_positions(timeline, "train+valid")
    folds = [train.window_positions(timeline, f"fold {k}") for k in range(1, 5)]
    assert len(full) == 800 and full.max() == 799
    assert [len(f) for f in folds] == sorted(len(f) for f in folds)
    assert folds[-1].max() < 0.85 * 800


def test_unknown_window_and_test_parts_stop_the_run(timeline, monkeypatch):
    with pytest.raises(ValueError, match="unknown window"):
        train.window_positions(timeline, "test")
    monkeypatch.setattr(train, "pool_positions", lambda tl: np.arange(len(tl)))
    with pytest.raises(TestSplitUsedError):
        train.window_positions(timeline, "train+valid")


def test_uncommitted_changes_stop_the_run(monkeypatch):
    monkeypatch.setattr(train, "git", lambda *a: "M src/x.py" if a[0] == "status" else "abc")
    with pytest.raises(SystemExit, match="uncommitted"):
        train.code_version(allow_dirty=False)
    assert train.code_version(allow_dirty=True) == {"commit": "abc", "dirty": True}

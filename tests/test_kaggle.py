import numpy as np
import pandas as pd
import pytest

from src.research.kaggle import random_fold, write_submission
from src.splits import pool_positions


@pytest.fixture
def timeline():
    return pd.DataFrame(
        {
            "Id": range(1, 11),
            "split": ["train"] * 5 + ["valid"] * 3 + ["test"] * 2,
            "t_min": [0.0, np.nan, 2, 3, 4, 5, 6, 7, 8, 9],
        }
    )


def test_pool_leaves_out_test_parts_and_parts_without_time(timeline):
    assert pool_positions(timeline).tolist() == [0, 2, 3, 4, 5, 6, 7]


def test_random_folds_cover_the_pool_once(timeline):
    folds = [random_fold(timeline, k) for k in range(4)]
    evaluated = np.sort(np.concatenate([f.evaluate for f in folds]))
    assert evaluated.tolist() == pool_positions(timeline).tolist()
    assert all(not set(f.train) & set(f.evaluate) for f in folds)


def test_submission_follows_the_sample_order(tmp_path):
    flags = pd.Series([True, False, True], index=[3, 1, 2])
    out = write_submission(flags, pd.Series([1, 2, 3]), tmp_path / "s.csv")
    assert out.Id.tolist() == [1, 2, 3]
    assert out.Response.tolist() == [0, 1, 1]
    assert (tmp_path / "s.csv").read_text().splitlines()[0] == "Id,Response"


@pytest.mark.parametrize("index", [[1, 2], [1, 2, 4], [1, 2, 2]])
def test_submission_stops_on_wrong_ids(tmp_path, index):
    with pytest.raises(ValueError):
        write_submission(pd.Series(True, index=index), pd.Series([1, 2, 3]), tmp_path / "s.csv")

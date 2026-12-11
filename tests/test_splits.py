import numpy as np
import pandas as pd
import pytest

from src.splits import EXCLUDED, TEST, TRAIN, VALID, assign_time_split


def make(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.Series(rng.uniform(0, 1700, n))
    t[:7] = np.nan  # parts with no timestamp
    return t


def test_splits_are_strictly_ordered_in_time():
    t = make()
    s = assign_time_split(t)
    assert t[s == TRAIN].max() <= t[s == VALID].min()
    assert t[s == VALID].max() <= t[s == TEST].min()


def test_parts_without_timestamp_are_excluded_and_nothing_else_is():
    t = make()
    s = assign_time_split(t)
    assert set(s[t.isna()]) == {EXCLUDED}
    assert EXCLUDED not in set(s[t.notna()])


def test_shares_are_close_to_requested():
    s = assign_time_split(make(n=10_000))
    known = s[s != EXCLUDED]
    shares = known.value_counts(normalize=True)
    assert shares[TRAIN] == pytest.approx(0.6, abs=0.01)
    assert shares[VALID] == pytest.approx(0.2, abs=0.01)
    assert shares[TEST] == pytest.approx(0.2, abs=0.01)


def test_order_of_rows_does_not_matter():
    t = make()
    shuffled = t.sample(frac=1, random_state=1)
    assert assign_time_split(t).equals(assign_time_split(shuffled).reindex(t.index))


@pytest.mark.parametrize("train,valid", [(0.9, 0.2), (0.0, 0.2), (0.6, -0.1), (1.0, 0.0)])
def test_bad_fractions_are_rejected(train, valid):
    with pytest.raises(ValueError):
        assign_time_split(make(), train=train, valid=valid)

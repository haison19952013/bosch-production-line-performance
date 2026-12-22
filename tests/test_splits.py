import numpy as np
import pandas as pd
import pytest

from src.splits import (
    EXCLUDED,
    TEST,
    TRAIN,
    VALID,
    TestSplitUsedError,
    assert_no_test,
    assign_time_split,
    inner_time_split,
    rolling_folds,
)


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


def timeline(n=20_000, seed=0, ties=True):
    """Parts with a start time (rounded, so many ties), a duration and a split label."""
    rng = np.random.default_rng(seed)
    t_min = rng.uniform(0, 1700, n)
    if ties:
        t_min = np.round(t_min, 0)
    t_min[:30] = np.nan  # no timestamp at all
    dur = rng.exponential(3.7, n)
    df = pd.DataFrame({"t_min": t_min, "t_max": t_min + dur})
    df["split"] = assign_time_split(df.t_min).to_numpy()
    return df


def test_rolling_folds_use_only_train_and_valid_parts():
    df = timeline()
    for f in rolling_folds(df):
        used = np.concatenate([f.train, f.evaluate])
        assert set(df.split.to_numpy()[used]) <= {TRAIN, VALID}
        assert_no_test(df.split.to_numpy()[used])  # does not raise


def test_rolling_folds_blocks_follow_each_other_and_train_precedes_evaluation():
    df = timeline()
    folds = rolling_folds(df)
    assert len(folds) == 4
    for a, b in zip(folds, folds[1:], strict=False):
        assert a.end <= b.origin  # blocks do not overlap
        assert a.origin < b.origin
    for f in folds:
        t = df.t_min.to_numpy()
        assert t[f.train].max() <= f.origin < t[f.evaluate].min()
        assert t[f.evaluate].max() <= f.end


def test_training_labels_exist_before_the_block_starts():
    df = timeline()
    for f in rolling_folds(df):
        assert (df.t_max.to_numpy()[f.train] < f.origin - f.delay).all()


def test_a_long_running_part_that_started_before_the_origin_is_not_trained_on():
    df = timeline(ties=False)
    f = rolling_folds(df)[0]
    late = df.index[(df.t_min <= f.origin) & (df.t_min > f.origin - 1)][0]
    df.loc[late, "t_max"] = f.origin + 50  # still on the line when the block starts
    f2 = rolling_folds(df, delay=f.delay)[0]
    assert late not in f2.train and late not in f2.evaluate


def test_parts_with_the_same_start_time_never_straddle_a_boundary():
    df = timeline(ties=True)
    for f in rolling_folds(df):
        t = df.t_min.to_numpy()
        assert not set(t[f.train]) & set(t[f.evaluate])


def test_training_windows_expand():
    df = timeline()
    folds = rolling_folds(df)
    for a, b in zip(folds, folds[1:], strict=False):
        assert set(a.train) <= set(b.train)


def test_rolling_folds_reject_blocks_past_the_end():
    with pytest.raises(ValueError):
        rolling_folds(timeline(), origins=(0.9,), width=0.15)


def test_assert_no_test_raises_on_a_test_part():
    with pytest.raises(TestSplitUsedError):
        assert_no_test(np.array([TRAIN, VALID, TEST]))


def test_inner_time_split_is_later_and_purged():
    rng = np.random.default_rng(0)
    t_min = rng.uniform(0, 100, 1000)
    t_max = t_min + rng.uniform(0, 10, 1000)
    fit, stop = inner_time_split(t_min, t_max, delay=2.0, share=0.15)
    cut = t_min[stop].min()
    assert len(stop) == 150
    assert t_max[fit].max() < cut - 2.0
    assert not set(fit) & set(stop)

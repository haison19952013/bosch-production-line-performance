import numpy as np

from src.research.recent import recent_median


def test_only_parts_that_finished_earlier_count():
    rng = np.random.default_rng(0)
    done = rng.integers(0, 60, 400).astype(float)  # many ties
    values = np.where(rng.random(400) < 0.3, np.nan, rng.normal(size=400))
    got = recent_median(values, done, window=50, min_parts=10)
    for i in range(400):
        earlier = np.flatnonzero((done < done[i]) & ~np.isnan(values))
        if np.isnan(values[i]) or len(earlier) < 10:
            assert np.isnan(got[i])
        elif len(earlier) <= 50:
            assert np.isclose(got[i], np.median(values[earlier]))


def test_the_window_forgets_old_parts_and_later_parts_change_nothing():
    done = np.arange(300.0)
    values = np.where(done < 150, 0.0, 5.0)
    got = recent_median(values, done, window=20, min_parts=10)
    assert np.isnan(got[:10]).all()
    assert got[150] == 0.0 and got[175] == 5.0
    changed = np.where(done > 200, 99.0, values)
    np.testing.assert_array_equal(got[:201], recent_median(changed, done, 20, 10)[:201])

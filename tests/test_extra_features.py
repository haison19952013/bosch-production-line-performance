import numpy as np
import pandas as pd

from src.research.extra_features import bucket_paths, line_durations, missing_indicators, path_codes

DATE_COLS = ["L0_S0_D1", "L0_S0_D2", "L0_S1_D3", "L1_S5_D4"]
NAN = np.nan


def test_line_durations_last_minus_first_per_line_nan_when_skipped():
    x = np.array(
        [
            [10, 12, 15, NAN],  # line 0 only: 15 - 10
            [NAN, NAN, 20, 30],  # line 0 one stamp (0), line 1 one stamp (0)
            [NAN, NAN, NAN, NAN],  # visits nothing
        ],
        dtype="float32",
    )
    out = line_durations(x, DATE_COLS)
    assert out["line_dur_L0"].tolist()[:2] == [5.0, 0.0]
    assert np.isnan(out["line_dur_L0"][2])
    assert np.isnan(out["line_dur_L1"][0])
    assert out["line_dur_L1"][1] == 0.0


def test_path_codes_mark_visited_stations_in_first_seen_order():
    x = np.array([[1, NAN, 2, NAN], [NAN, 3, NAN, 4], [NAN] * 4], dtype="float32")
    # stations in order: L0_S0, L0_S1, L1_S5
    assert path_codes(x, DATE_COLS).tolist() == ["110", "101", "000"]


def test_bucket_paths_ranks_by_train_frequency_and_pools_rare_and_unseen():
    train = pd.Series(["a"] * 5 + ["b"] * 3 + ["c"])
    codes = pd.Series(["b", "a", "c", "z"])
    out = bucket_paths(codes, train, min_count=3)
    assert out.tolist() == [1, 0, -1, -1]  # a most common (0), b next (1), rare and unseen -1


def test_missing_indicators():
    x = pd.DataFrame({"a": [1.0, NAN], "b": [NAN, NAN]})
    out = missing_indicators(x)
    assert out.columns.tolist() == ["na_a", "na_b"]
    assert out.to_numpy().tolist() == [[0, 1], [1, 1]]

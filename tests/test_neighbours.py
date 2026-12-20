import numpy as np
import pandas as pd

from src.neighbours import neighbour_features, shuffle_ids_within_start_time

NAN = np.nan


def pop():
    # rows are deliberately not in (t_min, Id) order; Id 7 has no timestamp
    return pd.DataFrame(
        {
            "Id": [10, 3, 11, 4, 7, 20],
            "t_min": [5.0, 1.0, 5.0, 1.0, NAN, 9.0],
            "t_max": [8.0, 4.0, 6.0, 4.0, NAN, 12.0],
        }
    )


def test_gaps_group_size_and_rank_follow_the_t_min_then_id_order():
    f = neighbour_features(pop())
    # order: (1, Id 3), (1, Id 4), (5, Id 10), (5, Id 11), (9, Id 20)
    by_id = f.set_index(pop().Id)
    assert by_id.loc[3, "gap_next"] == 1 and by_id.loc[4, "gap_next"] == 6  # 3 -> 4 -> 10
    assert by_id.loc[10, "gap_next"] == 1 and by_id.loc[11, "gap_next"] == 9
    assert np.isnan(by_id.loc[20, "gap_next"])
    assert by_id.loc[4, "gap_prev"] == 1 and np.isnan(by_id.loc[3, "gap_prev"])
    assert by_id.loc[3, "dt_next"] == 0 and by_id.loc[4, "dt_next"] == 4
    assert by_id.loc[[3, 4], "group_size"].tolist() == [2, 2]
    assert by_id.loc[[3, 4], "rank_in_group"].tolist() == [0, 1]
    assert by_id.loc[[10, 11], "rank_in_group"].tolist() == [0, 1]


def test_a_part_without_a_start_time_gets_missing_values():
    f = neighbour_features(pop()).set_index(pop().Id)
    assert f.loc[7].isna().all()


def test_strict_gap_needs_the_next_part_not_to_run_past_this_one():
    f = neighbour_features(pop()).set_index(pop().Id)
    # Id 10 ends at 8, its next part (Id 11) ends at 6: nothing later, so the gap is kept
    assert f.loc[10, "strict_gap_next"] == 1
    # Id 3 ends at 4 and so does its next part (Id 4): not later, kept
    assert f.loc[3, "strict_gap_next"] == 1
    # Id 4's next part (Id 10) ends at 8, after 4: dropped
    assert np.isnan(f.loc[4, "strict_gap_next"])


def test_features_do_not_depend_on_the_row_order():
    p = pop()
    a = neighbour_features(p).set_index(p.Id).sort_index()
    shuffled = p.sample(frac=1, random_state=3)
    b = neighbour_features(shuffled).set_index(shuffled.Id).sort_index()
    pd.testing.assert_frame_equal(a, b)


def test_shuffle_keeps_groups_and_ids_but_moves_them_between_parts():
    p = pd.DataFrame({"Id": np.arange(1000), "t_min": np.repeat(np.arange(100.0), 10)})
    p["t_max"] = p.t_min + 1
    s = shuffle_ids_within_start_time(p, seed=1)
    assert sorted(s.Id) == sorted(p.Id)
    assert (
        s.groupby("t_min").Id.apply(lambda x: sorted(x)) == p.groupby("t_min").Id.apply(sorted)
    ).all()
    assert (s.Id != p.Id).mean() > 0.5

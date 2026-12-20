import duckdb
import numpy as np
import pandas as pd
import pytest

from src.features import (
    SALT,
    add_route_flag,
    bucket_paths,
    category_value_counts,
    fit_category_codes,
    group_by_station,
    keep_part_sql,
    line_durations,
    line_of,
    load_category_codes,
    missing_indicators,
    path_codes,
    route_flag,
    sample_where,
    station_of,
)

DATE_COLS = ["L0_S0_D1", "L0_S0_D2", "L0_S1_D3", "L1_S5_D4"]
NAN = np.nan


def test_line_of():
    assert line_of("L3_S32_D3851") == "L3"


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


def test_station_of_numeric_and_date_names():
    assert station_of("L3_S32_F3850") == "L3_S32"
    assert station_of("L0_S0_D1") == "L0_S0"
    with pytest.raises(ValueError):
        station_of("Response")


def test_group_by_station_keeps_first_seen_order():
    cols = ["L0_S1_F2", "L0_S0_F0", "L0_S1_F4", "L3_S32_D3851"]
    assert group_by_station(cols) == {"L0_S1": [0, 2], "L0_S0": [1], "L3_S32": [3]}


def test_route_flag_needs_s32_and_no_s33():
    counts = pd.DataFrame(
        {"cnt_L3_S32": [1, 1, 0, 0], "cnt_L3_S33": [0, 2, 0, 3], "cnt_total": [5, 6, 7, 8]},
        index=pd.Index([10, 11, 12, 13], name="Id"),
    )
    assert route_flag(counts).tolist() == [True, False, False, False]
    out = add_route_flag(counts)
    assert list(out.columns) == ["route_flag", "cnt_L3_S32", "cnt_L3_S33", "cnt_total"]
    assert out.route_flag.dtype == "int8" and out.route_flag.tolist() == [1, 0, 0, 0]
    assert "route_flag" not in counts.columns  # the input is not modified


def test_sample_where_text_is_unchanged():
    expected = f"s.split = 'train' and (n.Response = 1 or hash(n.Id + {SALT}) % 100 < 10)"
    assert sample_where("train", 10) == expected


@pytest.fixture
def con():
    c = duckdb.connect()
    c.execute(
        "create table t as select range::BIGINT as Id, (range % 37 = 0)::TINYINT as Response "
        "from range(20000)"
    )
    return c


def _kept(con, pct: int) -> set[int]:
    return {r[0] for r in con.execute(f"select Id from t where {keep_part_sql(pct)}").fetchall()}


def test_keep_part_sql_keeps_all_failures_and_a_share_of_passes(con):
    fails = {r[0] for r in con.execute("select Id from t where Response = 1").fetchall()}
    n_pass = 20000 - len(fails)
    kept = _kept(con, 10)
    assert fails <= kept
    assert 0.08 < len(kept - fails) / n_pass < 0.12
    assert _kept(con, 3) <= kept  # a smaller share is contained in a larger one
    assert len(_kept(con, 100)) == 20000


def test_sample_where_matches_keep_part_sql_inside_the_split(con):
    con.execute("create table n as select * from t")
    con.execute(
        "create table s as select Id, "
        "case when Id < 10000 then 'train' else 'valid' end as split from t"
    )
    q = f"select n.Id from n join s using (Id) where {sample_where('train', 10)}"
    got = {r[0] for r in con.execute(q).fetchall()}
    assert got == {i for i in _kept(con, 10) if i < 10000}


def test_load_features_returns_rows_in_id_order(tmp_path, monkeypatch):
    import numpy as np

    import src.features as features

    n_parts = 3000
    ids = np.random.default_rng(0).permutation(np.arange(100, 100 + n_parts))  # shuffled on disk
    pd.DataFrame(
        {"Id": ids, "Response": (ids % 50 == 0).astype("int8"), "f1": ids * 1.0}
    ).to_parquet(tmp_path / "train_numeric.parquet")
    pd.DataFrame({"Id": ids, "split": "valid", "t_min": 5.0}).to_parquet(tmp_path / "split.parquet")
    monkeypatch.setattr(features, "PARQUET", tmp_path)
    cnt = pd.DataFrame({"cnt_x": 1}, index=pd.Index(ids, name="Id"))
    x, y, t = features.load_features("s.split = 'valid'", ["f1"], cnt)
    assert x.f1.tolist() == sorted(x.f1.tolist())  # rows sorted by Id
    assert (y == (np.sort(ids) % 50 == 0)).all() and len(t) == n_parts


def categorical_file(tmp_path):
    t = pd.DataFrame(
        {
            "Id": [5, 1, 4, 2, 3, 6],
            "L0_S0_F1": ["T1", "T1", "T1", "T2", "T2", None],  # T1 three times, T2 twice
            "L0_S0_F2": ["T9"] * 6,  # one level: a presence flag
            "L0_S1_F3": ["T1", "T2", "T3", None, None, None],  # every value once
        }
    )
    p = tmp_path / "cat.parquet"
    t.to_parquet(p)
    return p


def test_category_value_counts_use_only_the_given_parts(tmp_path):
    p = categorical_file(tmp_path)
    c = category_value_counts(np.array([1, 2, 3]), path=p, batch_size=2)
    assert c["L0_S0_F1"].to_dict() == {"T1": 1, "T2": 2}
    assert c["L0_S0_F2"].to_dict() == {"T9": 3}


def test_fit_category_codes_keeps_common_levels_and_drops_flag_columns(tmp_path):
    p = categorical_file(tmp_path)
    c = category_value_counts(np.arange(1, 7), path=p)
    levels = fit_category_codes(c, min_count=2)
    assert levels == {"L0_S0_F1": ["T1", "T2"]}  # F2 has one level, F3 has none common
    assert fit_category_codes(c, min_count=3) == {}  # only T1 reaches 3


def test_load_category_codes_orders_by_id_and_blanks_unseen_levels(tmp_path):
    p = categorical_file(tmp_path)
    levels = {"L0_S1_F3": ["T1", "T2"]}  # T3 was rare in training
    out = load_category_codes(np.array([3, 1, 4]), levels, path=p)
    col = out["cat_L0_S1_F3"]  # rows ordered by Id: 1, 3, 4
    assert col.isna().tolist() == [False, True, True]  # id 3 is null, id 4 is the unseen T3
    assert col.iloc[0] == "T2"
    assert list(col.cat.categories) == ["T1", "T2"]

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.features.tables import (
    SALT,
    category_value_counts,
    fit_category_codes,
    keep_part_sql,
    load_category_codes,
    sample_where,
)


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

    import src.features.tables as features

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

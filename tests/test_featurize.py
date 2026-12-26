import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from src.features.featurize import (
    FeatureSpec,
    add_route_flag,
    build_features,
    count_stations,
    route_flag,
)
from src.features.tables import (
    CATEGORICAL,
    category_value_counts,
    counts_with_flag,
    fit_category_codes,
    kept_columns,
    load_category_codes,
    load_features,
)
from src.my_dirs import PARQUET

NAN = np.nan
SPEC = FeatureSpec(
    numeric_columns=["L3_S33_F5", "L0_S10_F1", "L0_S2_F2", "L3_S32_F3", "L3_S32_F4"],
    kept_columns=["L0_S10_F1", "L3_S32_F4"],
    category_levels={"L3_S32_F9": ["T2", "T1"]},
)


@pytest.fixture
def parts():
    return pd.DataFrame(
        {
            "Id": [7, 3, 5],
            "L0_S10_F1": [0.1, NAN, 0.3],
            "L0_S2_F2": [NAN, NAN, 0.0],
            "L3_S32_F3": [1.0, 1.0, NAN],
            "L3_S32_F4": [NAN, 2.0, NAN],
            "L3_S33_F5": [NAN, 3.0, NAN],
            "L3_S32_F9": ["T1", "T99", None],
        },
        index=[10, 11, 12],
    )


def test_counts_order_stations_by_number_and_count_zero_as_filled(parts):
    out = count_stations(parts, SPEC.numeric_columns)
    assert list(out.columns) == ["cnt_L0_S2", "cnt_L0_S10", "cnt_L3_S32", "cnt_L3_S33", "cnt_total"]
    assert out.to_numpy().tolist() == [[0, 1, 1, 0, 2], [0, 0, 2, 1, 3], [1, 1, 0, 0, 2]]


def test_features_keep_row_order_and_blank_unknown_values(parts):
    x = build_features(parts, SPEC)
    assert list(x.columns)[0] == "route_flag"
    assert list(x.columns)[-3:] == ["L0_S10_F1", "L3_S32_F4", "cat_L3_S32_F9"]
    assert x.index.tolist() == [0, 1, 2]
    assert x.route_flag.tolist() == [1, 0, 0]
    assert x.cat_L3_S32_F9.cat.categories.tolist() == ["T2", "T1"]
    assert x.cat_L3_S32_F9.cat.codes.tolist() == [1, -1, -1]


def test_a_part_gets_the_same_features_alone_and_in_a_batch(parts):
    whole = build_features(parts, SPEC)
    single = [build_features(parts.iloc[[i]], SPEC) for i in range(len(parts))]
    pd.testing.assert_frame_equal(pd.concat(single, ignore_index=True), whole)


def test_column_order_and_extra_columns_do_not_matter(parts):
    other = parts[parts.columns[::-1]].assign(Response=1)
    pd.testing.assert_frame_equal(build_features(other, SPEC), build_features(parts, SPEC))


def test_missing_column_is_named(parts):
    with pytest.raises(ValueError, match="L3_S32_F4"):
        build_features(parts.drop(columns="L3_S32_F4"), SPEC)


def test_spec_survives_json():
    assert FeatureSpec.from_json(SPEC.to_json()) == SPEC


@pytest.mark.skipif(not (PARQUET / "split.parquet").exists(), reason="needs data files")
def test_same_features_as_the_training_tables():
    """Parity on about 2,000 train and valid parts, many of them failures or special-route.

    Uses the real data if it is there; ``test_end_to_end.py`` runs it again on made-up data.
    """
    counts = counts_with_flag()
    split = pd.read_parquet(PARQUET / "split.parquet")
    allowed = split.Id[split.split != "test"]
    numeric = pq.ParquetFile(PARQUET / "train_numeric.parquet")
    names = [c for c in numeric.schema_arrow.names if c not in ("Id", "Response")]
    raw = numeric.read_row_group(numeric.num_row_groups // 2).to_pandas()
    raw = raw[raw.Id.isin(allowed)]
    failed = raw[raw.Response == 1].head(300)
    special = raw[raw.Id.isin(counts.index[counts.route_flag == 1])].head(200)
    assert len(failed) > 100 and len(special) > 100
    raw = pd.concat([failed, special, raw.sample(1500, random_state=0)]).drop_duplicates("Id")
    ids = raw.Id.to_numpy()

    columns = ["L1_S24_F1114", "L2_S26_F3099", "L3_S32_F3854"]
    columns = [c for c in columns if c in pq.read_schema(CATEGORICAL).names]
    levels = fit_category_codes(category_value_counts(ids, columns=columns), min_count=2)
    assert "L3_S32_F3854" in levels
    parts = raw.merge(pd.read_parquet(CATEGORICAL, columns=["Id", *columns]), on="Id")
    spec = FeatureSpec(names, kept_columns(), levels)
    built = build_features(parts.sort_values("Id"), spec)

    x, _, _ = load_features("true", kept_columns(), counts, ids)
    table = pd.concat([x, load_category_codes(ids, levels)], axis=1)
    pd.testing.assert_frame_equal(built, table, check_exact=True)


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

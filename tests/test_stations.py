import pytest

from src.features.stations import (
    FLAG_GROUP,
    TOTAL_GROUP,
    column_group,
    group_by_station,
    line_of,
    station_of,
)


def test_line_of():
    assert line_of("L3_S32_D3851") == "L3"


def test_station_of_numeric_and_date_names():
    assert station_of("L3_S32_F3850") == "L3_S32"
    assert station_of("L0_S0_D1") == "L0_S0"
    with pytest.raises(ValueError):
        station_of("Response")


def test_group_by_station_keeps_first_seen_order():
    cols = ["L0_S1_F2", "L0_S0_F0", "L0_S1_F4", "L3_S32_D3851"]
    assert group_by_station(cols) == {"L0_S1": [0, 2], "L0_S0": [1], "L3_S32": [3]}


def test_column_group():
    assert column_group("route_flag") == (FLAG_GROUP, "flag")
    assert column_group("cnt_total") == (TOTAL_GROUP, "count")
    assert column_group("cnt_L3_S32") == ("L3_S32", "count")
    assert column_group("cat_L3_S32_F3854") == ("L3_S32", "categorical")
    assert column_group("L0_S1_F28") == ("L0_S1", "raw")

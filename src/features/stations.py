"""Names of the raw columns and the station, line or group each column belongs to."""

import re

STATION = re.compile(r"L(\d+)_S(\d+)_[FD]\d+$")  # numeric (F) or date (D) column name


def station_of(column: str) -> str:
    """Station of a feature column: ``L3_S32_F3850`` or ``L3_S32_D3851`` -> ``L3_S32``."""
    m = STATION.match(column)
    if m is None:
        raise ValueError(f"not a feature column name: {column!r}")
    line, station = m.groups()
    return f"L{line}_S{station}"


def line_of(column: str) -> str:
    """Production line of a feature column: ``L3_S32_D3851`` -> ``L3``."""
    return station_of(column).split("_")[0]


def group_by_station(columns: list[str]) -> dict[str, list[int]]:
    """Positions of the columns at each station, stations in order of first appearance."""
    groups: dict[str, list[int]] = {}
    for j, c in enumerate(columns):
        groups.setdefault(station_of(c), []).append(j)
    return groups


TOTAL_GROUP = "all stations (total count)"
FLAG_GROUP = "route flag"  # built from L3_S32 and L3_S33, so it belongs to no single station


def column_group(column: str) -> tuple[str, str]:
    """(station, family) of a working-model column.

    ``cnt_L3_S32`` -> ``("L3_S32", "count")``, ``cat_L3_S32_F3854`` -> ``("L3_S32",
    "categorical")``, ``L3_S32_F3850`` -> ``("L3_S32", "raw")``. The route flag combines two
    stations and ``cnt_total`` covers all of them, so each is its own group.
    """
    if column == "route_flag":
        return FLAG_GROUP, "flag"
    if column == "cnt_total":
        return TOTAL_GROUP, "count"
    if column.startswith("cnt_"):
        return column.removeprefix("cnt_"), "count"
    if column.startswith("cat_"):
        return station_of(column.removeprefix("cat_")), "categorical"
    return station_of(column), "raw"

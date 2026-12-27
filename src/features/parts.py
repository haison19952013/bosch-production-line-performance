"""Read files of raw parts for scoring, and refuse files that the model cannot score correctly.

``parts_from_records`` does the same for parts that arrive one by one, as in a request to the API.
The columns of a part may be spread over several Parquet files that share ``Id``, like Bosch's
numeric and categorical files. Every problem raises ``BadPartsError`` with a message that names the
file and the columns.
"""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.features.featurize import FeatureSpec


class BadPartsError(ValueError):
    """The input files cannot be scored."""


def _some(names) -> str:
    names = [str(n) for n in names]
    return ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")


def _is_text(t: pa.DataType) -> bool:
    if pa.types.is_dictionary(t):
        t = t.value_type
    return pa.types.is_string(t) or pa.types.is_large_string(t) or pa.types.is_null(t)


def _is_number(t: pa.DataType) -> bool:
    return pa.types.is_floating(t) or pa.types.is_integer(t) or pa.types.is_null(t)


def columns_per_file(paths: list[Path], spec: FeatureSpec) -> dict[Path, list[str]]:
    """Which needed columns to read from which file; checks names and types, not values."""
    found: dict[str, Path] = {}
    for path in paths:
        if not path.is_file():
            raise BadPartsError(f"{path} does not exist")
        try:
            schema = pq.read_schema(path)
        except pa.ArrowInvalid as e:
            raise BadPartsError(f"{path} is not a Parquet file") from e
        if "Id" not in schema.names or not pa.types.is_integer(schema.field("Id").type):
            raise BadPartsError(f"{path} has no whole-number column Id")
        names = set(schema.names)
        needed = [c for c in spec.raw_columns() if c in names]
        if twice := [c for c in needed if c in found]:
            raise BadPartsError(f"columns in more than one file: {_some(twice)}")
        text = set(spec.category_levels)
        ok = {c: (_is_text if c in text else _is_number)(schema.field(c).type) for c in needed}
        if wrong := [c for c in needed if not ok[c]]:
            raise BadPartsError(f"{path} has columns of the wrong type: {_some(wrong)}")
        found |= dict.fromkeys(needed, path)
    if missing := [c for c in spec.raw_columns() if c not in found]:
        raise BadPartsError(f"{len(missing)} columns are missing: {_some(missing)}")
    return {p: [c for c in spec.raw_columns() if found[c] == p] for p in paths}


def check_ids(paths: list[Path]) -> int:
    """Number of parts; every file must hold the same parts, each once."""
    first = None
    for path in paths:
        ids = pq.read_table(path, columns=["Id"]).column("Id")
        if ids.null_count:
            raise BadPartsError(f"{path} has {ids.null_count} rows without Id")
        ids = np.sort(ids.to_numpy())
        if len(ids) == 0:
            raise BadPartsError(f"{path} has no parts")
        repeated = np.unique(ids[1:][ids[1:] == ids[:-1]])
        if len(repeated):
            raise BadPartsError(f"{path} has the same Id more than once: {_some(repeated)}")
        if first is not None and not np.array_equal(first, ids):
            odd = np.setxor1d(first, ids)
            raise BadPartsError(f"{path} and {paths[0]} hold different parts: Id {_some(odd)}")
        first = ids
    return len(first)


def iter_parts(
    paths: list[Path], spec: FeatureSpec, batch_size: int = 50_000
) -> Iterator[pd.DataFrame]:
    """Checked raw parts, ready for ``build_features``, in batches that fit in memory.

    Rows come in the order of the file with the most needed columns. The needed columns of the
    other files are held in memory, so they should be few (13 for the categorical file).
    """
    columns = columns_per_file(paths, spec)
    check_ids(paths)
    main = max(columns, key=lambda p: len(columns[p]))
    others = [
        pd.read_parquet(p, columns=["Id", *c]).set_index("Id")
        for p, c in columns.items()
        if p != main and c
    ]
    numeric = [c for c in columns[main] if c in set(spec.numeric_columns)]
    for batch in pq.ParquetFile(main).iter_batches(batch_size, columns=["Id", *columns[main]]):
        df = batch.to_pandas()
        rows = [o.loc[df.Id].reset_index(drop=True) for o in others]
        df = pd.concat([df, *rows], axis=1)
        infinite = np.isinf(df[numeric].to_numpy(dtype="float32")).any(axis=0)
        if infinite.any():
            raise BadPartsError(
                f"{main} has infinite values in {_some(np.array(numeric)[infinite])}"
            )
        yield df


def read_results(path: Path) -> pd.DataFrame:
    """Known results: ``Id``, ``Response`` (0 or 1) and ``t_max`` (when the part finished)."""
    if not path.is_file():
        raise BadPartsError(f"{path} does not exist")
    try:
        names = pq.read_schema(path).names
    except pa.ArrowInvalid as e:
        raise BadPartsError(f"{path} is not a Parquet file") from e
    if missing := [c for c in ("Id", "Response", "t_max") if c not in names]:
        raise BadPartsError(f"{path} has no column {_some(missing)}")
    df = pd.read_parquet(path, columns=["Id", "Response", "t_max"])
    if df.empty:
        raise BadPartsError(f"{path} has no parts")
    if df.isna().any(axis=None):
        raise BadPartsError(f"{path} has empty values; leave out parts without a result")
    if not df.Response.isin([0, 1]).all():
        raise BadPartsError(f"{path} has values other than 0 and 1 in Response")
    if df.Id.duplicated().any():
        raise BadPartsError(f"{path} has the same Id more than once")
    return df


def unknown_columns(numeric: dict, categorical: dict, spec: FeatureSpec) -> list[str]:
    """Names in one record that the model does not know.

    They must be refused: a misspelled column would otherwise count as "not measured".
    """
    known = set(spec.numeric_columns)
    return [
        *(c for c in numeric if c not in known),
        *(c for c in categorical if c not in spec.category_levels),
    ]


def parts_from_records(records: list[tuple[int, dict, dict]], spec: FeatureSpec) -> pd.DataFrame:
    """Raw parts, ready for ``build_features``, from (Id, numeric values, categorical values).

    A record holds only what was measured; every other column is missing.
    """
    ids = [r[0] for r in records]
    if len(set(ids)) < len(ids):
        raise BadPartsError("the same Id appears more than once")
    position = {c: j for j, c in enumerate(spec.numeric_columns)}
    x = np.full((len(records), len(position)), np.nan)
    codes = {c: [r[2].get(c) for r in records] for c in spec.category_levels}
    for i, (part, numeric, categorical) in enumerate(records):
        if unknown := unknown_columns(numeric, categorical, spec):
            raise BadPartsError(f"part {part} has unknown columns: {_some(unknown)}")
        for c, v in numeric.items():
            x[i, position[c]] = v
    with np.errstate(
        over="ignore"
    ):  # the model works in float32, where a huge number becomes infinite
        infinite = np.isinf(x.astype("float32")).any()
    if infinite:
        raise BadPartsError("infinite values")
    numbers = pd.DataFrame(x, columns=spec.numeric_columns)
    text = pd.DataFrame(codes, index=numbers.index, dtype="str")
    return pd.concat([pd.Series(ids, name="Id"), numbers, text], axis=1)


def strange_limits(
    ranges: dict[str, list[float]], columns: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Lowest and highest number per column that is not strange.

    A number is strange when it lies further outside the training range than that range is wide.
    Warning at the range itself would hit 12% of the valid parts; this limit hits 0.055%.
    """
    low, high = np.array([ranges[c] for c in columns], dtype="float64").reshape(-1, 2).T
    return low - (high - low), high + (high - low)


def strange_values(
    numeric: dict, categorical: dict, spec: FeatureSpec, ranges: dict[str, list[float]]
) -> list[tuple[str, str]]:
    """(column, reason) for values of one record that can be scored but look wrong."""
    out = []
    lowest, highest = strange_limits(ranges, list(numeric))
    for (c, v), least, most in zip(numeric.items(), lowest, highest, strict=True):
        low, high = ranges[c]
        if not least <= v <= most:
            out.append((c, f"{v:g} is far outside the training range ({low:g} to {high:g})"))
    for c, v in categorical.items():
        if v not in spec.category_levels[c]:
            out.append((c, f"code {v!r} is rare or new to the model and counts as not measured"))
    return out

"""Rebuild the data and feature Parquet files in dependency order.

Usage:
    uv run python -m src.build                    # every step except CSV conversion
    uv run python -m src.build --list             # print the steps and their status, run nothing
    uv run python -m src.build --only split,sample
    uv run python -m src.build --force            # rerun steps whose outputs already exist
    uv run python -m src.build --from-csv         # also convert the raw CSVs first (slow)

Each step runs its script in ``scripts/`` as a subprocess, so every script still runs alone.
A step is skipped when all its outputs exist, unless ``--force``. Rerunning one step does not
rerun the steps after it: name them with ``--only`` and ``--force``. Reports in
``docs/results/`` are not built here; run the experiment scripts for those.
"""

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from src.my_dirs import DOCS_DATA, PARQUET, ROOT, SCRIPTS, raw_csv


@dataclass(frozen=True)
class Step:
    name: str
    script: Path
    inputs: tuple[Path, ...]
    outputs: tuple[Path, ...]
    args: tuple[str, ...] = ()
    from_csv: bool = False  # True: only run with --from-csv or when named in --only


NUMERIC = PARQUET / "train_numeric.parquet"
DATE = PARQUET / "train_date.parquet"
CATEGORICAL = PARQUET / "train_categorical.parquet"
TEST_NUMERIC = PARQUET / "test_numeric.parquet"  # unlabelled Kaggle test parts
TEST_CATEGORICAL = PARQUET / "test_categorical.parquet"
TEST_DATE = PARQUET / "test_date.parquet"
DATE_SUMMARY = PARQUET / "train_date_summary.parquet"
TEST_DATE_SUMMARY = PARQUET / "test_date_summary.parquet"  # unlabelled Kaggle test parts
SPLIT = PARQUET / "split.parquet"
SELECTED = DOCS_DATA / "selected_columns.csv"

STEPS: tuple[Step, ...] = (
    Step(
        "convert",
        SCRIPTS / "data" / "convert_to_parquet.py",
        inputs=(
            raw_csv("train_numeric"),
            raw_csv("train_date"),
            raw_csv("train_categorical"),
            raw_csv("test_numeric"),
            raw_csv("test_categorical"),
            raw_csv("test_date"),
        ),
        outputs=(NUMERIC, DATE, CATEGORICAL, TEST_NUMERIC, TEST_CATEGORICAL, TEST_DATE),
        args=(
            "train_numeric",
            "train_date",
            "train_categorical",
            "test_numeric",
            "test_categorical",
            "test_date",
        ),
        from_csv=True,
    ),
    Step(
        "date_summary",
        SCRIPTS / "data" / "check_date.py",
        inputs=(DATE, NUMERIC),
        outputs=(DATE_SUMMARY,),
    ),
    Step(
        "test_date_summary",
        SCRIPTS / "data" / "make_test_date_summary.py",
        inputs=(raw_csv("test_date"),),
        outputs=(TEST_DATE_SUMMARY,),
    ),
    Step(
        "split",
        SCRIPTS / "data" / "make_split.py",
        inputs=(NUMERIC, DATE_SUMMARY),
        outputs=(SPLIT,),
    ),
    Step(
        "sample",
        SCRIPTS / "data" / "make_sample.py",
        inputs=(NUMERIC,),
        outputs=(PARQUET / "train_numeric_sample10.parquet",),
    ),
    Step(
        "station_counts",
        SCRIPTS / "features" / "make_station_counts.py",
        inputs=(NUMERIC,),
        outputs=(PARQUET / "station_counts.parquet",),
    ),
    Step(
        "test_station_counts",
        SCRIPTS / "features" / "make_station_counts.py",
        inputs=(TEST_NUMERIC, PARQUET / "station_counts.parquet"),
        outputs=(PARQUET / "test_station_counts.parquet",),
        args=("test",),
    ),
    Step(
        "select_columns",
        SCRIPTS / "features" / "select_columns.py",
        inputs=(NUMERIC, SPLIT),
        outputs=(SELECTED,),
    ),
    Step(
        "station_features",
        SCRIPTS / "features" / "make_station_features.py",
        inputs=(NUMERIC, SELECTED),
        outputs=(PARQUET / "station_features.parquet", PARQUET / "station_features_z.parquet"),
    ),
    Step(
        "date_features",
        SCRIPTS / "features" / "make_date_features.py",
        inputs=(DATE,),
        outputs=(PARQUET / "date_features.parquet",),
    ),
    Step(
        "path_features",
        SCRIPTS / "features" / "make_path_features.py",
        inputs=(DATE,),
        outputs=(PARQUET / "path_features.parquet",),
    ),
    Step(
        "test_date_features",
        SCRIPTS / "features" / "make_date_features.py",
        inputs=(DATE, TEST_DATE),
        outputs=(PARQUET / "test_date_features.parquet",),
        args=("test",),
    ),
    Step(
        "test_path_features",
        SCRIPTS / "features" / "make_path_features.py",
        inputs=(DATE, TEST_DATE),
        outputs=(PARQUET / "test_path_features.parquet",),
        args=("test",),
    ),
    Step(
        "neighbour_features",
        SCRIPTS / "features" / "make_neighbour_features.py",
        inputs=(DATE_SUMMARY, TEST_DATE_SUMMARY),
        outputs=(
            PARQUET / "neighbour_features.parquet",
            PARQUET / "test_neighbour_features.parquet",
        ),
    ),
)


def select_steps(
    only: list[str] | None, from_csv: bool, steps: tuple[Step, ...] = STEPS
) -> list[Step]:
    """Steps to consider, always in dependency order.

    With ``only``, exactly the named steps (unknown names raise ValueError). Without it, every
    step, leaving out the CSV conversion unless ``from_csv``.
    """
    if only:
        names = [s.name for s in steps]
        unknown = [n for n in only if n not in names]
        if unknown:
            raise ValueError(f"unknown step(s) {unknown}; choose from {names}")
        return [s for s in steps if s.name in only]
    return [s for s in steps if from_csv or not s.from_csv]


def dependency_errors(steps: tuple[Step, ...] = STEPS) -> list[str]:
    """Inputs made by a step that is not earlier in ``steps``. Empty when the order is right."""
    made_by = {o: s.name for s in steps for o in s.outputs}
    done: set[Path] = set()
    errors = []
    for s in steps:
        for i in s.inputs:
            if i in made_by and i not in done:
                errors.append(f"{s.name} needs {i.name}, made later by {made_by[i]}")
        done.update(s.outputs)
    return errors


def needs_run(step: Step, force: bool) -> bool:
    """True if forced or any output is missing."""
    return force or not all(o.exists() for o in step.outputs)


def command(step: Step) -> list[str]:
    """The subprocess command: this Python interpreter, the script, its arguments."""
    return [sys.executable, str(step.script), *step.args]


def _rel(p: Path) -> str:
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.build", description=__doc__.splitlines()[0])
    ap.add_argument("--list", action="store_true", help="print the steps in order, run nothing")
    ap.add_argument("--only", help="comma-separated step names, e.g. split,sample")
    ap.add_argument("--force", action="store_true", help="rerun steps whose outputs exist")
    ap.add_argument("--from-csv", action="store_true", help="include the CSV conversion step")
    a = ap.parse_args(argv)
    only = [n.strip() for n in a.only.split(",") if n.strip()] if a.only else None
    try:
        steps = select_steps(only, a.from_csv)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2

    if a.list:
        for i, s in enumerate(steps, 1):
            status = "to run" if needs_run(s, a.force) else "done, skip"
            outs = ", ".join(_rel(o) for o in s.outputs)
            print(f"{i}. {s.name:<16} {_rel(s.script):<45} -> {outs}  [{status}]")
        return 0

    for s in steps:
        if not needs_run(s, a.force):
            print(f"skip {s.name}: outputs exist (use --force to rerun)")
            continue
        missing = [i for i in s.inputs if not i.exists()]
        if missing:
            print(f"{s.name}: missing input {', '.join(_rel(m) for m in missing)}", file=sys.stderr)
            return 1
        print(f"run  {s.name}: {_rel(s.script)} {' '.join(s.args)}".rstrip(), flush=True)
        rc = subprocess.run(command(s), cwd=ROOT).returncode
        if rc != 0:
            print(f"{s.name} failed with exit code {rc}", file=sys.stderr)
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())

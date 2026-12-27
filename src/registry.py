"""Choose which saved model is in use, and go back to the one before.

Usage:
    uv run python src/registry.py list
    uv run python src/registry.py log
    uv run python src/registry.py promote part_failure_xgb/<version> --reason "weekly training" \\
        --parts new_numeric.parquet new_categorical.parquet
    uv run python src/registry.py rollback --reason "too many false alarms"

src/score.py, src/monitor.py and src/api.py use the model in use unless ``--model`` is given.
Restart a running service after a change.

``promote`` scores ``--parts`` with the new and the current model and stops when they hardly agree,
which means that something is broken. It cannot tell which one is better. ``--force`` promotes
anyway, and the log says so. The first model needs no ``--parts``.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from src.features.parts import BadPartsError, iter_parts
from src.model import registry as reg
from src.model.bundle import Bundle
from src.my_dirs import MODELS


def scores(paths: list[Path], bundle: Bundle) -> np.ndarray:
    return np.concatenate([bundle.predict(parts) for parts in iter_parts(paths, bundle.spec)])


def promote(args: argparse.Namespace) -> None:
    name = reg.model_name(args.models, args.model)
    current = reg.read(args.models)["current"]
    if name == current:
        raise reg.RegistryError(f"{name} is already in use")
    new = reg.load_usable(args.models, name)
    checks = [reg.check_code(new)]
    if current and args.parts:
        old = reg.load_usable(args.models, current)
        checks += reg.compare(scores(args.parts, new), scores(args.parts, old))
    elif current and not args.force:
        raise reg.RegistryError("give --parts to compare the new model with the current one")
    for c in checks:
        limits = f"{c['value']:.2f} ({c['low']:.2f} to {c['high']:.2f})"
        print(f"{'ok' if c['ok'] else 'FAILED':8}{c['name']:43}{limits}")
    reg.promote(args.models, name, checks, args.reason, args.force)
    print(f"in use: {name} (before: {current or 'none'})")


def rollback(args: argparse.Namespace) -> None:
    before = reg.read(args.models)["current"]
    after = reg.rollback(args.models, args.reason)["current"]
    print(f"in use: {after} (before: {before})")


def show_list(args: argparse.Namespace) -> None:
    table = reg.overview(args.models)
    print("no saved models" if table.empty else table.to_string(index=False))


def show_log(args: argparse.Namespace) -> None:
    for e in reg.read(args.models)["log"]:
        forced = ", forced" if e.get("forced") else ""
        print(f"{e['time_utc']}  {e['action']}{forced}  {e['model']}  {e['reason']}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="python src/registry.py", description=__doc__.splitlines()[0])
    ap.add_argument("--models", type=Path, default=MODELS, help="folder with the saved models")
    todo = ap.add_subparsers(required=True, metavar="list|log|promote|rollback")
    todo.add_parser("list", help="all saved models").set_defaults(run=show_list)
    todo.add_parser("log", help="every change so far").set_defaults(run=show_log)
    p = todo.add_parser("promote", help="put a model in use")
    p.add_argument("model", help="<name>/<version>, or its folder")
    p.add_argument("--parts", type=Path, nargs="+", help="Parquet files of recent parts")
    p.add_argument("--reason", required=True)
    p.add_argument("--force", action="store_true", help="promote although a check failed")
    p.set_defaults(run=promote)
    p = todo.add_parser("rollback", help="go back to the model before")
    p.add_argument("--reason", required=True)
    p.set_defaults(run=rollback)
    args = ap.parse_args()
    try:
        args.run(args)
    except (reg.RegistryError, BadPartsError) as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()

"""Check a batch of new parts, and check the model once results are known.

Usage:
    uv run python src/monitor.py --parts new_numeric.parquet new_categorical.parquet \\
        --scores data/scores/*.parquet --results results.parquet \\
        --out data/monitoring/2026-12-27.json

The model is the one in use (src/registry.py); ``--model <folder>`` chooses another.
``--parts`` compares the batch with the training parts and needs no results. ``--scores`` (files
written by src/score.py) with ``--results`` compares probabilities with what really happened.
Either part can be used alone.

The results file has one row per part whose final check is known: ``Id``, ``Response`` (1 is a
failure) and ``t_max`` (when the part finished). src/score.py takes the same file.

``warn`` means: look at it. It does not say what is wrong, and nothing is changed or stopped. Bad
input ends the run with exit code 1.
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.featurize import build_features
from src.features.parts import BadPartsError, iter_parts, read_results
from src.model.bundle import Bundle, load_bundle
from src.model.monitoring import (
    Check,
    check_batch,
    check_results,
    count_bins,
    describe,
    moved_columns,
    unusual_stations,
)
from src.model.operating_point import recent_failure_rate
from src.model.registry import RegistryError, model_folder
from src.my_dirs import MODELS


def look_at_parts(paths: list[Path], bundle: Bundle) -> dict:
    """Checks of a batch of parts, and what else differs from the training period."""
    columns = list(bundle.reference["columns"])
    edges = [np.array(v["edges"], "float32") for v in bundle.reference["columns"].values()]
    counts, rows = 0, []
    for parts in iter_parts(paths, bundle.spec):
        x = build_features(parts, bundle.spec)
        counts = counts + count_bins(x, columns, edges)
        rows.append(
            describe(parts, x, bundle.spec, bundle.ranges).assign(p=bundle.model.predict(x))
        )
    rows = pd.concat(rows, ignore_index=True)
    return {
        "parts": len(rows),
        "checks": check_batch(rows, bundle.reference, bundle.alert["threshold"]),
        "unusual_stations": unusual_stations(rows, bundle.reference),
        "moved_columns": moved_columns(counts, bundle.reference),
    }


def look_at_results(score_paths: list[Path], results: pd.DataFrame) -> list[Check]:
    """Checks of the scored parts whose result is known."""
    scores = pd.concat([pd.read_parquet(p, columns=["Id", "probability"]) for p in score_paths])
    if scores.Id.duplicated().any():
        raise BadPartsError("the score files hold the same Id more than once")
    known = results.merge(scores, on="Id")
    return check_results(
        known.Response.to_numpy(), known.probability.to_numpy(), known.t_max.to_numpy()
    )


def as_text(report: dict) -> str:
    """The report for a person to read."""
    lines = [f"model {report['model']}"]
    for c in report["checks"]:
        limits = (
            "" if c["value"] is None else f"{c['value']:.4f} ({c['low']:.4f} to {c['high']:.4f})"
        )
        lines.append(f"{c['status']:8}{c['name']:33}{limits:29}{c['text']}")
    if stations := report.get("unusual_stations"):
        some = [f"{s['station']} {s['share']:.1%}" for s in stations[:8]]
        lines.append(f"visited more or less than in any training batch: {', '.join(some)}")
    if columns := report.get("moved_columns"):
        some = [f"{c['column']} (PSI {c['psi']:.1f})" for c in columns]
        lines.append(f"values moved most, normal in this factory: {', '.join(some)}")
    if (rate := report.get("recent_failure_rate")) is not None:
        lines.append(f"recent failure rate: {rate:.3%}")
    warned = sum(c["status"] == "warn" for c in report["checks"])
    return "\n".join([*lines, f"{warned} warnings"])


def main() -> None:
    ap = argparse.ArgumentParser(prog="python src/monitor.py", description=__doc__.splitlines()[0])
    ap.add_argument("--model", type=Path, help="saved model (default: the one in use)")
    ap.add_argument("--parts", type=Path, nargs="+", help="Parquet files of the new parts")
    ap.add_argument("--scores", type=Path, nargs="+", help="files written by src/score.py")
    ap.add_argument("--results", type=Path, help="Parquet file with Id, Response and t_max")
    ap.add_argument("--out", type=Path, help="write the report as JSON as well")
    args = ap.parse_args()
    if not args.parts and not args.results:
        sys.exit("error: give --parts, or --results with --scores")
    if bool(args.results) != bool(args.scores):
        sys.exit("error: --results and --scores belong together")
    try:
        folder = model_folder(MODELS, args.model)
    except RegistryError as e:
        sys.exit(f"error: {e}")
    bundle = load_bundle(folder)
    if not bundle.reference:
        sys.exit(f"error: {folder} was saved without a reference; train the model again")
    report = {"model": f"{bundle.metadata['name']}/{bundle.metadata['version']}", "checks": []}
    try:
        if args.parts:
            report |= look_at_parts(args.parts, bundle)
        if args.results:
            results = read_results(args.results)
            report["checks"] = report["checks"] + look_at_results(args.scores, results)
            report["recent_failure_rate"] = recent_failure_rate(
                results, bundle.alert["recent_parts"]
            )
    except BadPartsError as e:
        sys.exit(f"error: {e}")
    report["checks"] = [asdict(c) for c in report["checks"]]
    print(as_text(report))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

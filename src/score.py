"""Score a file of new parts with a saved model: a probability and an alert for each part.

Usage:
    uv run python src/score.py --model models/model_s/<version> \\
        --parts data/parquet/test_numeric.parquet data/parquet/test_categorical.parquet \\
        --out data/scores/new_parts.parquet --recent-rate 0.0058

``--parts`` takes one or more Parquet files that share ``Id``. ``--recent-rate`` is the failure rate
of the last 100,000 parts whose final check is known (``trailing_failure_rate`` in
src/model/operating_point.py). Without it, or with a small file, the scores are not shifted to it
and the output says so.

Output columns: ``Id``, ``probability`` (of the model), ``alert_probability`` (after the shift, or
the same as ``probability`` without one), ``alert``, ``rule`` and ``model``. A bad input file stops
the run with exit code 1 before anything is written.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.parts import BadPartsError, iter_parts
from src.model.bundle import Bundle, load_bundle
from src.model.operating_point import alerts


def score_files(paths: list[Path], bundle: Bundle, recent_rate: float | None) -> pd.DataFrame:
    """One row per part. All parts of the files are one batch for the alert rule."""
    ids, p = [], []
    for parts in iter_parts(paths, bundle.spec):
        ids.append(parts.Id.to_numpy())
        p.append(bundle.predict(parts))
    p = np.concatenate(p)
    shifted, flag, rule = alerts(p, bundle.alert["threshold"], recent_rate)
    return pd.DataFrame(
        {
            "Id": np.concatenate(ids),
            "probability": p,
            "alert_probability": shifted,
            "alert": flag,
            "rule": rule,
            "model": f"{bundle.metadata['name']}/{bundle.metadata['version']}",
        }
    )


def write_scores(scores: pd.DataFrame, out: Path) -> None:
    """Write next to ``out`` and rename, so that ``out`` never holds half a result."""
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    scores.to_parquet(part, index=False)
    part.replace(out)


def main() -> None:
    ap = argparse.ArgumentParser(prog="python src/score.py", description=__doc__.splitlines()[0])
    ap.add_argument("--model", type=Path, required=True, help="folder written by src/train.py")
    ap.add_argument("--parts", type=Path, nargs="+", required=True, help="Parquet files of parts")
    ap.add_argument("--out", type=Path, required=True, help="Parquet file to write")
    ap.add_argument("--recent-rate", type=float, help="recent failure rate, for example 0.0058")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing --out file")
    args = ap.parse_args()
    start = time.time()
    if args.recent_rate is not None and not 0 < args.recent_rate < 1:
        sys.exit("error: --recent-rate must be between 0 and 1, for example 0.0058")
    if args.out.resolve() in [p.resolve() for p in args.parts]:
        sys.exit("error: --out is one of the input files")
    if args.out.exists() and not args.overwrite:
        sys.exit(f"error: {args.out} exists; pass --overwrite to replace it")
    if not (args.model / "metadata.json").is_file():
        sys.exit(f"error: {args.model} is not a saved model")
    try:
        scores = score_files(args.parts, load_bundle(args.model), args.recent_rate)
    except BadPartsError as e:
        sys.exit(f"error: {e}")
    write_scores(scores, args.out)
    print(f"{len(scores):,} parts, {scores.alert.sum():,} alerts ({time.time() - start:.0f}s)")
    print(f"rule: {scores.rule[0]}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

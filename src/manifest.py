"""Checksums of the data files, so that a model can say exactly which data it was trained on.

The data itself cannot be shared, but docs/data/data_manifest.json can: size, rows and SHA-256 per
file. Training stops when a file on disk differs from it.

Usage:
    uv run python src/manifest.py            # compare the files on disk with the saved manifest
    uv run python src/manifest.py --write    # save the current files as the new manifest
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import pyarrow.parquet as pq

from src.my_dirs import DATA_MANIFEST as MANIFEST
from src.my_dirs import PARQUET, ROOT

TRAINING_FILES = (
    "train_numeric.parquet",
    "train_categorical.parquet",
    "train_date_summary.parquet",
    "split.parquet",
    "station_counts.parquet",
)
SCORING_FILES = ("test_numeric.parquet", "test_categorical.parquet")  # unlabelled Kaggle parts


def code_state() -> dict:
    """The commit that is checked out, and whether files differ from it.

    ``exercises/`` does not count: no code of the project uses the learner's own files there.
    """

    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True)
        return done.stdout.strip()

    changes = git("status", "--porcelain", "--", ".", ":(exclude)exercises")
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(changes)}


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha256_json(value) -> str:
    """Hash of a JSON value that does not depend on key order or line endings."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def describe(names: tuple[str, ...], folder: Path = PARQUET) -> dict[str, dict]:
    """Size in bytes, rows and SHA-256 of each Parquet file."""
    return {
        n: {
            "bytes": (folder / n).stat().st_size,
            "rows": pq.read_metadata(folder / n).num_rows,
            "sha256": sha256_file(folder / n),
        }
        for n in names
    }


def check(names: tuple[str, ...], folder: Path = PARQUET, manifest: Path = MANIFEST) -> dict:
    """The saved entries of ``names``; stops when a file on disk is not the one in the manifest."""
    saved = json.loads(manifest.read_text(encoding="utf-8"))
    found = describe(names, folder)
    changed = [n for n in names if saved.get(n) != found[n]]
    if changed:
        raise ValueError(f"data files differ from {manifest.name}: {', '.join(changed)}")
    return found


def main() -> None:
    ap = argparse.ArgumentParser(prog="python src/manifest.py", description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true", help="save the current files as the manifest")
    names = TRAINING_FILES + SCORING_FILES
    if ap.parse_args().write:
        MANIFEST.write_text(json.dumps(describe(names), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {MANIFEST}: {len(names)} files")
    else:
        check(names)
        print(f"{len(names)} files match {MANIFEST.name}")


if __name__ == "__main__":
    main()

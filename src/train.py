"""Train the working model from a config file and save it as a folder in ``models/``.

Usage:
    uv run python src/train.py                                  # config.json
    uv run python src/train.py --config other.json
    uv run python src/train.py --window "fold 4"                # training parts of a rolling fold
    uv run python src/train.py --allow-dirty                    # with uncommitted changes

The run stops when a data file differs from docs/data/data_manifest.json, when a part of our own
test split would be used, or when the code has uncommitted changes (the saved commit would not
describe the code that ran).
"""

import argparse
import hashlib
import platform
import subprocess
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CONFIG_FILE, load_config
from src.features.tables import value_ranges
from src.manifest import TRAINING_FILES, check, sha256_json
from src.model.bundle import Bundle, save_bundle
from src.model.calibration import theory_threshold
from src.model.working_model import category_candidates, fit, load_training
from src.my_dirs import MODELS, ROOT
from src.splits import assert_no_test, load_timeline, pool_positions, rolling_folds

LIBRARIES = ("xgboost", "imbalanced-learn", "scikit-learn", "numpy", "pandas", "pyarrow", "duckdb")


def window_positions(tl: pd.DataFrame, window: str) -> np.ndarray:
    """Row positions of the parts to train on; never a part of the test split."""
    if window == "train+valid":
        pos = pool_positions(tl)
    else:
        folds = {f.name: f.train for f in rolling_folds(tl)}
        if window not in folds:
            raise ValueError(f"unknown window {window!r}; use 'train+valid' or {list(folds)}")
        pos = folds[window]
    assert_no_test(tl.split.to_numpy()[pos])
    return pos


def git(*args: str) -> str:
    done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def code_version(allow_dirty: bool) -> dict:
    """Commit and whether there are uncommitted changes, which stop the run by default."""
    dirty = bool(git("status", "--porcelain"))
    if dirty and not allow_dirty:
        raise SystemExit("uncommitted changes: commit them first, or pass --allow-dirty")
    return {"commit": git("rev-parse", "HEAD"), "dirty": dirty}


def train(config: dict, out: Path, code: dict) -> Path:
    """Fit the model of ``config`` and save it in ``out/<name>/<time of the run>``."""
    now = datetime.now(UTC)
    data = check(TRAINING_FILES)
    tl = load_timeline()
    parts = tl.iloc[window_positions(tl, config["training"]["window"])]
    ids = parts.Id.to_numpy()
    x, y, spec = load_training(ids, category_candidates(tl), config["training"]["pool_pct"])
    model = fit(x, y, config=config)
    alert = config["alert"]
    metadata = {
        "name": config["name"],
        "version": now.strftime("%Y%m%d-%H%M%S"),
        "created_utc": now.isoformat(timespec="seconds"),
        "legitimacy_class": config["legitimacy_class"],
        "code": code,
        "config": config,
        "config_sha256": sha256_json(config),
        "feature_spec_sha256": sha256_json(spec.to_json()),
        "training": {
            "parts": len(parts),
            "failures": int(parts.Response.sum()),
            "prevalence": float(parts.Response.mean()),
            "t_min": [float(parts.t_min.min()), float(parts.t_min.max())],
            "ids_sha256": hashlib.sha256(np.sort(ids).astype("<i8").tobytes()).hexdigest(),
        },
        "data": data,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "libraries": {n: version(n) for n in LIBRARIES},
        "uv_lock_sha256": sha256_json((ROOT / "uv.lock").read_text(encoding="utf-8")),
    }
    rule = {"threshold": theory_threshold(alert["cost_false_alarm"], alert["cost_miss"]), **alert}
    folder = out / config["name"] / metadata["version"]
    return save_bundle(folder, Bundle(model, spec, rule, metadata, value_ranges()))


def main() -> None:
    ap = argparse.ArgumentParser(prog="python src/train.py", description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=CONFIG_FILE)
    ap.add_argument("--window", help="overrides training.window of the config")
    ap.add_argument("--out", type=Path, default=MODELS)
    ap.add_argument("--allow-dirty", action="store_true", help="train with uncommitted changes")
    args = ap.parse_args()
    config = load_config(args.config)
    if args.window:
        config["training"]["window"] = args.window
    start = time.time()
    folder = train(config, args.out, code_version(args.allow_dirty))
    print(f"saved {folder} ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()

"""Train the working model from a config file and save it as a folder in ``models/``.

Usage:
    uv run python src/train.py                                  # config.json
    uv run python src/train.py --config other.json
    uv run python src/train.py --window "fold 4"                # training parts of a rolling fold
    uv run python src/train.py --allow-dirty                    # with uncommitted changes

The window ``all`` uses our own test split too. That is for the model in use, made after the final
test (docs/results/final_test.md); it leaves no labelled part to test this model on. Every other
window stops on a part of the test split. The run also stops when a data file differs from
docs/data/data_manifest.json, or when the code has uncommitted changes (the saved commit would not
describe the code that ran). A finished run is added to the list that src/runs.py shows.
"""

import argparse
import hashlib
import json
import platform
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CONFIG_FILE, load_config
from src.features.featurize import FeatureSpec, build_features
from src.features.parts import iter_parts
from src.features.tables import CATEGORICAL, value_ranges
from src.manifest import TRAINING_FILES, check, code_state, sha256_json
from src.model.bundle import Bundle, save_bundle
from src.model.calibration import theory_threshold
from src.model.monitoring import (
    build_reference,
    count_bins,
    describe,
    fit_edges,
    station_columns,
)
from src.model.tracking import TRAINING, log_run
from src.model.working_model import WorkingModel, category_candidates, fit, load_training
from src.my_dirs import MODELS, PARQUET, ROOT
from src.splits import assert_no_test, load_timeline, pool_positions, rolling_folds

LIBRARIES = ("xgboost", "imbalanced-learn", "scikit-learn", "numpy", "pandas", "pyarrow", "duckdb")


def window_positions(tl: pd.DataFrame, window: str) -> np.ndarray:
    """Row positions of the parts to train on. Only ``all`` may hold parts of the test split."""
    if window == "all":
        return np.flatnonzero(tl.t_min.notna())
    if window == "train+valid":
        pos = pool_positions(tl)
    else:
        folds = {f.name: f.train for f in rolling_folds(tl)}
        if window not in folds:
            raise ValueError(
                f"unknown window {window!r}; use 'all', 'train+valid' or {list(folds)}"
            )
        pos = folds[window]
    assert_no_test(tl.split.to_numpy()[pos])
    return pos


def code_version(allow_dirty: bool) -> dict:
    """Commit and whether there are uncommitted changes, which stop the run by default."""
    code = code_state()
    if code["dirty"] and not allow_dirty:
        raise SystemExit("uncommitted changes: commit them first, or pass --allow-dirty")
    return code


def make_reference(
    parts: pd.DataFrame,
    model: WorkingModel,
    spec: FeatureSpec,
    edges: list[np.ndarray],
    threshold: float,
) -> dict:
    """What the training ``parts`` (``Id`` and ``t_min``) look like, for src/monitor.py.

    Every training part is read and scored, not only the sample that the model was fitted on.
    """
    start = parts.set_index("Id").t_min
    counts, rows, ranges = 0, [], value_ranges()
    for raw in iter_parts([PARQUET / "train_numeric.parquet", CATEGORICAL], spec):
        raw = raw[raw.Id.isin(start.index)].reset_index(drop=True)
        if raw.empty:
            continue
        x = build_features(raw, spec)
        counts = counts + count_bins(x, spec.kept_columns, edges)
        rows.append(describe(raw, x, spec, ranges).assign(p=model.predict(x)))
    rows = pd.concat(rows, ignore_index=True)
    bins = (spec.kept_columns, edges, counts)
    stations = [c.removeprefix("cnt_") for c in station_columns(x)]
    return build_reference(rows, start.loc[rows.Id].to_numpy(), stations, bins, threshold)


def train(config: dict, out: Path, code: dict) -> Path:
    """Fit the model of ``config`` and save it in ``out/<name>/<time of the run>``."""
    now = datetime.now(UTC)
    data = check(TRAINING_FILES)
    tl = load_timeline()
    parts = tl.iloc[window_positions(tl, config["training"]["window"])]
    ids = parts.Id.to_numpy()
    x, y, spec = load_training(ids, category_candidates(tl), config["training"]["pool_pct"])
    edges = fit_edges(x.iloc[::3], spec.kept_columns)  # a third is plenty for deciles
    model = fit(x, y, config=config)
    del x
    alert = config["alert"]
    threshold = theory_threshold(alert["cost_false_alarm"], alert["cost_miss"])
    reference = make_reference(parts, model, spec, edges, threshold)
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
    rule = {"threshold": threshold, **alert}
    folder = out / config["name"] / metadata["version"]
    return save_bundle(folder, Bundle(model, spec, rule, metadata, value_ranges(), reference))


def add_to_runs(folder: Path, start: float, end: float) -> None:
    """Add the saved model to the list of runs. How good it is, is not known at this point."""
    saved = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    facts = {k: saved["training"][k] for k in ("parts", "failures", "prevalence")}
    tags = {
        **saved["code"],
        "model": f"{saved['name']}/{saved['version']}",
        "folder": folder,
        "training_ids_sha256": saved["training"]["ids_sha256"],
        "config_sha256": saved["config_sha256"],
    }
    log_run(TRAINING, saved["version"], saved["config"], facts, tags, start, end)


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
    end = time.time()
    print(f"saved {folder} ({end - start:.0f}s)")
    add_to_runs(folder, start, end)


if __name__ == "__main__":
    main()

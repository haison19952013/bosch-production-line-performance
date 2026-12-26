"""A trained model as one folder that holds everything scoring needs, and where it came from.

model_seed<k>.ubj   one XGBoost model per seed, in XGBoost's own format (no pickle)
feature_spec.json   columns and categorical levels for ``build_features``
ranges.json         smallest and largest training value per numeric column, to warn about
                    strange input (missing in models saved before 2026-12-26)
reference.json      what batches of training parts looked like, for src/monitor.py (missing in
                    models saved before the monitoring of week 8d)
scoring.json        probability correction and alert rule
metadata.json       code version, config, data and part checksums, library versions, and the
                    SHA-256 of the files above, which ``load_bundle`` checks
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.features.featurize import FeatureSpec, build_features
from src.manifest import sha256_file
from src.model.working_model import WorkingModel


@dataclass
class Bundle:
    model: WorkingModel
    spec: FeatureSpec
    alert: dict  # threshold, cost_false_alarm, cost_miss, recent_parts
    metadata: dict
    ranges: dict[str, list[float]] = field(default_factory=dict)
    reference: dict = field(default_factory=dict)

    def predict(self, parts: pd.DataFrame) -> np.ndarray:
        """Failure probability of raw parts, before any shift to the recent failure rate."""
        return self.model.predict(build_features(parts, self.spec))


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8", newline="\n")


def save_bundle(folder: Path, bundle: Bundle) -> Path:
    """Write ``bundle`` to the new ``folder``.

    The files go to a temporary folder first, so ``folder`` never holds half a model.
    """
    if folder.exists():
        raise FileExistsError(f"{folder} exists; a saved model is never overwritten")
    part = folder.with_name(folder.name + ".part")
    part.mkdir(parents=True)
    names = [f"model_seed{k}.ubj" for k in range(len(bundle.model.models))]
    for name, m in zip(names, bundle.model.models, strict=True):
        m.save_model(part / name)
    (part / "feature_spec.json").write_text(bundle.spec.to_json(), encoding="utf-8", newline="\n")
    _write_json(
        part / "scoring.json",
        {"models": names, "pass_share": bundle.model.pass_share, "alert": bundle.alert},
    )
    if bundle.ranges:
        _write_json(part / "ranges.json", bundle.ranges)
    if bundle.reference:
        text = json.dumps(bundle.reference, separators=(",", ":"))  # long lists, so no indent
        (part / "reference.json").write_text(text, encoding="utf-8", newline="\n")
    files = {p.name: sha256_file(p) for p in sorted(part.iterdir())}
    _write_json(part / "metadata.json", {**bundle.metadata, "files": files})
    part.rename(folder)
    return folder


def load_bundle(folder: Path) -> Bundle:
    """Read a saved model; stops when a file is missing or was changed after saving."""
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    for name, digest in metadata["files"].items():
        if not (folder / name).exists() or sha256_file(folder / name) != digest:
            raise ValueError(f"{folder / name} is missing or was changed after saving")
    scoring = json.loads((folder / "scoring.json").read_text(encoding="utf-8"))
    models = []
    for name in scoring["models"]:
        m = XGBClassifier(enable_categorical=True)
        m.load_model(folder / name)
        models.append(m)
    spec = FeatureSpec.from_json((folder / "feature_spec.json").read_text(encoding="utf-8"))
    ranges, reference = (
        json.loads((folder / name).read_text(encoding="utf-8")) if name in metadata["files"] else {}
        for name in ("ranges.json", "reference.json")
    )
    model = WorkingModel(models, scoring["pass_share"])
    return Bundle(model, spec, scoring["alert"], metadata, ranges, reference)

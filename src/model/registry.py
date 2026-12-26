"""Which saved model is in use, which ones were in use before, and why it changed.

``models/registry.json`` holds

current    the model in use, as ``<name>/<version>``
previous   the models to go back to, the last one is the newest
log        every change, with the checks that were made

``promote`` puts a new model in use when ``compare`` finds nothing broken. It does not ask the new
model to be better: waiting for that proof cost more than it saved (docs/results/replay.md).
``rollback`` goes back to the model before. A running service keeps its model until a restart.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.model.bundle import Bundle, load_bundle
from src.model.operating_point import flag_top

FILE = "registry.json"
TOP = 0.01
# Healthy models up to 20 batches apart stay inside these limits, broken ones do not
# (docs/results/promotion_check.md)
MIN_SHARED = 0.10  # share of the riskiest 1% that both models agree on; chance gives 0.01
MAX_RATIO = 2.5  # of the mean probabilities, in either direction
MIN_PARTS = 1_000


class RegistryError(ValueError):
    """The registry cannot do what was asked; nothing was changed."""


def read(models: Path) -> dict:
    path = models / FILE
    if not path.is_file():
        return {"current": None, "previous": [], "log": []}
    return json.loads(path.read_text(encoding="utf-8"))


def _write(models: Path, registry: dict) -> None:
    """Write next to the file and rename, so the registry is never half written."""
    part = models / (FILE + ".part")
    part.write_text(json.dumps(registry, indent=1) + "\n", encoding="utf-8", newline="\n")
    part.replace(models / FILE)


def saved_models(models: Path) -> dict[str, dict]:
    """Metadata of every ``<name>/<version>`` folder written by src/train.py, oldest first."""
    found = {}
    for path in sorted(models.glob("*/*/metadata.json")):
        name = path.parent.relative_to(models).as_posix()
        meta = json.loads(path.read_text(encoding="utf-8"))
        if name == f"{meta.get('name')}/{meta.get('version')}":  # not the models of experiments
            found[name] = meta
    return dict(sorted(found.items(), key=lambda m: m[1]["version"]))


def model_name(models: Path, wanted: str) -> str:
    """``<name>/<version>`` of a model given that way or as a folder."""
    folder = models / wanted
    if not folder.is_dir():
        folder = Path(wanted)
    try:
        name = folder.resolve().relative_to(models.resolve()).as_posix()
    except ValueError:
        name = None
    if name not in saved_models(models):
        raise RegistryError(f"{wanted} is not a saved model in {models}")
    return name


def model_folder(models: Path, chosen: Path | None) -> Path:
    """The folder ``chosen`` by the user, or that of the current model."""
    if chosen is None:
        current = read(models)["current"]
        if current is None:
            raise RegistryError(
                "no model is in use; run src/registry.py promote, or give --model <folder>"
            )
        chosen = models / current
    if not (chosen / "metadata.json").is_file():
        raise RegistryError(f"{chosen} is not a saved model")
    return chosen


def load_usable(models: Path, name: str) -> Bundle:
    """The model, or ``RegistryError`` when a command could not run with it."""
    try:
        bundle = load_bundle(models / name)
    except (OSError, ValueError) as e:
        raise RegistryError(f"{name} cannot be loaded: {e}") from e
    if not bundle.ranges or not bundle.reference:
        raise RegistryError(f"{name} was saved without value ranges or a reference; train it again")
    if (kind := bundle.metadata["legitimacy_class"]) != "part_only":
        raise RegistryError(f"{name} is a {kind} model; only part_only models may be used")
    return bundle


def compare(new: np.ndarray, old: np.ndarray) -> list[dict]:
    """Do two models agree roughly on the same parts? Finds broken models, not worse ones."""
    if len(new) < MIN_PARTS:
        raise RegistryError(f"{len(new):,} parts are too few to compare, {MIN_PARTS:,} are needed")
    a, b = flag_top(new, TOP), flag_top(old, TOP)
    shared, ratio = float((a & b).sum() / b.sum()), float(np.mean(new) / np.mean(old))
    return [
        {"name": "riskiest 1% shared with the current model", "value": shared,
         "low": MIN_SHARED, "high": 1.0, "ok": shared >= MIN_SHARED},
        {"name": "mean probability against the current model", "value": ratio,
         "low": 1 / MAX_RATIO, "high": MAX_RATIO, "ok": 1 / MAX_RATIO <= ratio <= MAX_RATIO},
    ]  # fmt: skip


def check_code(bundle: Bundle) -> dict:
    """A model trained with uncommitted changes cannot be made again."""
    clean = not bundle.metadata["code"]["dirty"]
    return {"name": "code was committed", "value": float(clean), "low": 1.0, "high": 1.0,
            "ok": clean}  # fmt: skip


def promote(models: Path, name: str, checks: list[dict], reason: str, force: bool = False) -> dict:
    """Put ``name`` in use. A failed check stops this unless ``force``; the log keeps both."""
    registry = read(models)
    if name == registry["current"]:
        raise RegistryError(f"{name} is already in use")
    failed = [c["name"] for c in checks if not c["ok"]]
    if failed and not force:
        raise RegistryError(f"not promoted, failed: {'; '.join(failed)}")
    old = registry["current"]
    if old:
        registry["previous"].append(old)
    return _switch(models, registry, "promote", name, reason, checks=checks, forced=bool(failed))


def rollback(models: Path, reason: str) -> dict:
    """Go back to the model before the current one, after checking that it still loads."""
    registry = read(models)
    if not registry["previous"]:
        raise RegistryError("there is no earlier model to go back to")
    load_usable(models, registry["previous"][-1])
    return _switch(models, registry, "rollback", registry["previous"].pop(), reason)


def _switch(models: Path, registry: dict, action: str, name: str, reason: str, **more) -> dict:
    registry["log"].append(
        {
            "time_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "action": action,
            "model": name,
            "replaced": registry["current"],
            "reason": reason,
            **more,
        }
    )
    registry["current"] = name
    _write(models, registry)
    return registry


def overview(models: Path) -> pd.DataFrame:
    """One row per saved model, oldest first."""
    registry = read(models)
    rows = []
    for name, m in saved_models(models).items():
        use = "in use" if name == registry["current"] else ""
        if not use and name in registry["previous"]:
            use = "earlier"
        rows.append(
            {
                "model": name,
                "use": use,
                "training parts": f"{m['training']['parts']:,}",
                "trained up to": f"{m['training']['t_min'][1]:.1f}",
                "commit": m["code"]["commit"][:7] + ("+changes" if m["code"]["dirty"] else ""),
            }
        )
    return pd.DataFrame(rows)

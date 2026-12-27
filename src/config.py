"""Settings of the XGBoost model, read from ``config.json`` in the project root.

This is the only place that reads the file. A change there changes the XGBoost model in training,
scoring and every experiment. JSON has no comments, so the meaning of the settings is here:

name                        folder name of the saved models, ``models/<name>/``; before week 7.6
                            it was ``model_s``, and old notes call the model "S"
legitimacy_class            ``part_only``: the XGBoost model uses only the part's own row, never
                            ``Id`` or copies
training.window             ``all`` since the final test (week 8.3): every labelled part with a
                            timestamp; ``train+valid``; or ``fold 1`` to ``fold 4`` (training parts
                            of a fold)
training.pool_pct           percent of the passes (hash of ``Id``) that the sampler draws from
training.failures_per_pass  class mix after under-sampling
training.seeds              one model per seed; the scores are averaged
xgboost                     passed to XGBoost. ``n_jobs`` stays 5: scores depend on the thread count
alert.cost_false_alarm      cost of inspecting a good part; Scania APS costs, Bosch publishes none
alert.cost_miss             assumed cost of a missed failure
alert.recent_parts          finished parts to look back on for the recent failure rate
"""

import json
from pathlib import Path

from src.my_dirs import ROOT

CONFIG_FILE = ROOT / "config.json"
KEYS = {
    "training": {"window", "pool_pct", "failures_per_pass", "seeds"},
    "alert": {"cost_false_alarm", "cost_miss", "recent_parts"},
}


def load_config(path: Path = CONFIG_FILE) -> dict:
    """Read a settings file; stops when a setting is missing or misspelled."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    wrong = {"name", "legitimacy_class", "xgboost", *KEYS} ^ set(config)
    for section, keys in KEYS.items():
        wrong |= {f"{section}.{k}" for k in keys ^ set(config.get(section, {}))}
    if wrong:
        raise ValueError(f"{path}: missing or unknown settings: {', '.join(sorted(wrong))}")
    return config


CONFIG = load_config()
COST_FP, COST_FN = CONFIG["alert"]["cost_false_alarm"], CONFIG["alert"]["cost_miss"]
RECENT_PARTS = CONFIG["alert"]["recent_parts"]

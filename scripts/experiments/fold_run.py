"""Score settings of the model on the four rolling folds and add the result to the list of runs.

Usage:
    uv run python scripts/experiments/fold_run.py --name current
    uv run python scripts/experiments/fold_run.py --name "depth 6" --set xgboost.max_depth=6

``--set`` changes settings of config.json for this run only. A run takes 1 to 3 minutes; look at
the runs with ``uv run python src/runs.py``. Test split never read.

To try something, not to choose the XGBoost model: the more settings are compared on the same folds,
the more the best one is luck. A change of the XGBoost model needs a rule written down before the
run (docs/roadmap.md).
"""

import argparse
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import pandas as pd

from src.config import CONFIG
from src.manifest import code_state
from src.model.tracking import FOLDS, log_run
from src.research.fold_models import WORKERS, fold_metrics, fold_scores


def changed(config: dict, changes: list[str]) -> dict:
    """A copy of ``config`` with changes such as ``xgboost.max_depth=6``."""
    config = copy.deepcopy(config)
    for change in changes:
        name, _, value = change.partition("=")
        section, _, key = name.partition(".")
        if key not in config.get(section, {}):
            raise SystemExit(f"error: config.json has no setting {name}")
        config[section][key] = json.loads(value)
    return config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True, help="name of the run in the list")
    ap.add_argument("--set", nargs="+", default=[], metavar="SECTION.SETTING=VALUE")
    args = ap.parse_args()
    config, start = changed(CONFIG, args.set), time.time()
    tags = {**code_state(), "changes": " ".join(args.set) or "none"}
    with ProcessPoolExecutor(WORKERS) as pool:
        scores = pd.concat(pool.map(partial(fold_scores, config=config), range(4)))
    metrics = fold_metrics(scores)
    log_run(FOLDS, args.name, config, metrics, tags, start, time.time())
    for k, v in metrics.items():
        print(f"{k:22}{', '.join(f'{x:.4f}' for x in v) if isinstance(v, list) else f'{v:.4f}'}")


if __name__ == "__main__":
    main()

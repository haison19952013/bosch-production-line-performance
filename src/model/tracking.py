"""A list of all training and fold runs, kept by MLflow in the file ``mlruns.db`` on this computer.

It answers "which settings gave which result, with which code". Open it with src/runs.py. Which
model is in use is not decided here but in the registry (``src.model.registry``).
"""

import os
from pathlib import Path

from src.my_dirs import RUNS

TRAINING, FOLDS = "training", "rolling folds"  # the two lists (MLflow calls them experiments)
# MLflow reports its use to its makers unless told not to; it reads this when it is imported
PRIVATE = {
    "MLFLOW_DISABLE_TELEMETRY": "true",
    "DO_NOT_TRACK": "true",
    "MLFLOW_DISABLE_AGENT_HINT": "1",
}


def address(db: Path = RUNS) -> str:
    return f"sqlite:///{db.as_posix()}"


def flat(settings: dict, prefix: str = "") -> dict[str, str]:
    """``{"xgboost": {"max_depth": 4}}`` as ``{"xgboost.max_depth": "4"}``."""
    out = {}
    for k, v in settings.items():
        out |= flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": str(v)}
    return out


def log_run(
    experiment: str,
    name: str,
    config: dict,
    metrics: dict[str, float | list[float]],
    tags: dict,
    start: float,
    end: float,
    db: Path = RUNS,
) -> str:
    """Save one finished run and return its id. ``start`` and ``end`` are ``time.time()``.

    A list in ``metrics`` is one value per fold, which MLflow draws as a line.
    """
    os.environ.update(PRIVATE)
    from mlflow import MlflowClient  # here, because it takes seconds and reads PRIVATE
    from mlflow.entities import Metric, Param

    ms = int(end * 1000)
    points = [
        Metric(k, float(x), ms, step)
        for k, v in metrics.items()
        for step, x in (enumerate(v, 1) if isinstance(v, list) else [(0, v)])
    ]
    client = MlflowClient(tracking_uri=address(db))
    found = client.get_experiment_by_name(experiment)
    files = (db.parent / "mlruns").as_uri()  # stays empty: models are saved in models/
    where = found.experiment_id if found else client.create_experiment(experiment, files)
    labels = {k: str(v) for k, v in tags.items()}
    run = client.create_run(where, int(start * 1000), labels, run_name=name).info.run_id
    client.log_batch(run, points, [Param(k, v) for k, v in flat(config).items()])
    client.set_terminated(run, end_time=ms)
    return run

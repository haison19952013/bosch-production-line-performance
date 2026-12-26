import os
import subprocess
import sys

import pytest

from src.model.tracking import address, flat, log_run
from src.my_dirs import ROOT


def test_a_run_can_be_read_back_with_its_settings_and_results(tmp_path):
    db = tmp_path / "runs.db"
    config = {"name": "m", "xgboost": {"max_depth": 4}, "training": {"seeds": [0, 1]}}
    metrics = {"pr_auc": 0.11, "pr_auc_fold": [0.1, 0.2]}
    for name in ("first", "second"):
        run = log_run("folds", name, config, metrics, {"dirty": False}, 100.0, 160.0, db)

    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=address(db))
    assert len(client.search_experiments(filter_string="name = 'folds'")) == 1
    saved = client.get_run(run)
    assert saved.info.run_name == "second" and saved.info.status == "FINISHED"
    assert saved.info.end_time - saved.info.start_time == 60_000
    assert saved.data.params["xgboost.max_depth"] == "4"
    assert saved.data.metrics["pr_auc"] == pytest.approx(0.11)
    assert saved.data.tags["dirty"] == "False"
    history = {m.step: m.value for m in client.get_metric_history(run, "pr_auc_fold")}
    assert history == {1: 0.1, 2: 0.2}


def test_mlflow_does_not_report_to_its_makers(tmp_path):
    """In a new process without the variables of pytest and CI, which switch it off too."""
    code = f"""
from pathlib import Path
from src.model.tracking import log_run
log_run("x", "y", {{}}, {{"a": 1.0}}, {{}}, 0.0, 1.0, Path({str(tmp_path / "runs.db")!r}))
from mlflow.telemetry.utils import is_telemetry_disabled
from mlflow.telemetry.client import get_telemetry_client
assert is_telemetry_disabled() and get_telemetry_client() is None
"""
    script = tmp_path / "check_reports.py"
    script.write_text(code)
    ci = ("CI", "GITHUB_ACTIONS", "PYTEST_CURRENT_TEST", "DO_NOT_TRACK", "MLFLOW_DISABLE_TELEMETRY")
    env = {k: v for k, v in os.environ.items() if k not in ci}
    done = subprocess.run(
        [sys.executable, script], cwd=ROOT, env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr


def test_settings_are_flattened():
    assert flat({"a": {"b": {"c": 1}}, "d": None}) == {"a.b.c": "1", "d": "None"}

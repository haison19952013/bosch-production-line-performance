"""The commands a user runs, one after another, on made-up data: build, train, score and serve."""

import json
import os
import socket
import sqlite3
import subprocess
import sys
import time
from contextlib import contextmanager

import httpx
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from src.features.featurize import count_stations, route_flag
from src.my_dirs import ROOT
from src.synthetic import write_data


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return tmp_path_factory.mktemp("made_up") / "data"


def run(folder, *args) -> str:
    """Run one of our files as a user does, with ``BOSCH_DATA`` set to the made-up data."""
    done = subprocess.run(
        [sys.executable, *map(str, args)],
        cwd=ROOT,
        env={**os.environ, "BOSCH_DATA": str(folder)},
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


@contextmanager
def service(folder):
    """The running service with the model in use, started as a user does, on a free port."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    command = [sys.executable, "src/api.py", "--port", str(port)]
    env = {**os.environ, "BOSCH_DATA": str(folder)}
    process = subprocess.Popen(command, cwd=ROOT, env=env, stderr=subprocess.DEVNULL)
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30) as client:
            for _ in range(120):
                assert process.poll() is None, "the service stopped"
                try:
                    client.get("/health")
                    break
                except httpx.TransportError:
                    time.sleep(0.25)
            yield client
    finally:
        process.terminate()
        process.wait(10)


def as_request(numeric: pd.DataFrame, categorical: pd.DataFrame) -> dict:
    """Rows of the part files as a client sends them: measured values only."""
    parts = []
    for (_, a), (_, b) in zip(numeric.iterrows(), categorical.iterrows(), strict=True):
        assert a.Id == b.Id
        values = a.drop("Id").dropna()
        codes = b[["L3_S32_F3854"]].dropna()  # the only categorical column the model keeps
        parts.append({"id": int(a.Id), "numeric": dict(values), "categorical": dict(codes)})
    return {"parts": parts}


def test_build_train_score_and_serve_find_the_planted_route(folder):
    run(folder, "src/synthetic.py", "--out", folder)
    run(folder, "src/build.py", "--only", "split,station_counts")
    parity = "tests/test_featurize.py::test_same_features_as_the_training_tables"
    assert "1 passed" in run(folder, "-m", "pytest", "-q", parity)  # training and scoring agree
    run(folder, "src/manifest.py", "--write")
    run(folder, "src/train.py", "--allow-dirty")
    (model,) = (folder / "models" / "part_failure_xgb").iterdir()
    # --force: the code may have uncommitted changes during a test
    first = f"part_failure_xgb/{model.name}"
    promote = ["src/registry.py", "promote", "--force", "--reason", "test"]
    assert f"in use: {first}" in run(folder, *promote, first)
    files = [folder / "parquet" / f"test_{n}.parquet" for n in ("numeric", "categorical")]
    out = folder / "scores.parquet"
    score = ["src/score.py", "--parts", *files, "--out", out]
    printed = run(folder, *score, "--recent-rate", 0.025)
    assert "shifted to a failure rate of 2.500%" in printed

    scores = pd.read_parquet(out)
    numeric = pd.read_parquet(files[0])
    y = pd.read_parquet(folder / "parquet" / "test_labels.parquet").Response
    route = route_flag(count_stations(numeric, [c for c in numeric.columns if c != "Id"]))
    assert scores.Id.tolist() == numeric.Id.tolist()
    assert scores.alert[route].mean() > 0.95  # parts of the risky route are flagged
    assert scores.alert[~route].mean() < 0.10  # and few others
    assert average_precision_score(y, scores.probability) > 8 * y.mean()

    # a results file gives the recent failure rate, and the monitor accepts the same files
    known = pd.read_parquet(folder / "parquet" / "test_labels.parquet")
    results = folder / "results.parquet"
    known.assign(t_max=range(len(known))).to_parquet(results)
    printed = run(folder, *score, "--results", results, "--overwrite")
    assert f"shifted to a failure rate of {y.mean():.3%}" in printed
    report = folder / "report.json"
    monitor = ["src/monitor.py", "--parts", *files, "--scores", out]
    printed = run(folder, *monitor, "--results", results, "--out", report)
    status = {c["name"]: c["status"] for c in json.loads(report.read_text())["checks"]}
    assert status.pop("real against predicted failures") == "ok"
    assert status.pop("recall in the top 1%") == "ok"
    assert set(status.values()) == {"skipped"}  # one training batch does not show what is usual
    assert f"recent failure rate: {y.mean():.3%}" in printed and "0 warnings" in printed

    # the service gives exactly the scores of the file; after a promotion and a restart it holds the
    # new model, and after a rollback and a restart the first one again
    run(folder, "src/train.py", "--window", "fold 4", "--allow-dirty")
    (second,) = {f"part_failure_xgb/{p.name}" for p in model.parent.iterdir()} - {first}
    body = as_request(numeric.head(200), pd.read_parquet(files[1]).head(200))
    same = {}
    steps = [
        (None, first),
        ([*promote, second, "--parts", *files], second),
        (["src/registry.py", "rollback", "--reason", "test"], first),
    ]
    for step, expected in steps:
        if step:
            assert f"in use: {expected}" in run(folder, *step)
        with service(folder) as client:
            assert client.get("/health").json() == {"status": "ok", "model": expected}
            answer = client.post("/v1/score", json=body).json()["parts"]
        assert [p["id"] for p in answer] == scores.Id.head(200).tolist()
        found = [p["probability"] for p in answer]
        same[expected] = found == scores.probability.head(200).tolist()
    assert same == {first: True, second: False}

    with sqlite3.connect(folder / "mlruns.db") as db:  # both trainings are in the list of runs
        listed = db.execute("select value from tags where key = 'model'").fetchall()
    assert sorted(listed) == sorted([(first,), (second,)])


def test_made_up_data_never_replaces_other_data(tmp_path):
    (tmp_path / "parquet").mkdir()
    with pytest.raises(FileExistsError):
        write_data(tmp_path, 10, 10)

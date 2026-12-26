"""The commands a user runs, one after another, on made-up data: build, train and score."""

import os
import subprocess
import sys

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


def test_build_train_and_score_find_the_planted_route(folder):
    run(folder, "src/synthetic.py", "--out", folder)
    run(folder, "src/build.py", "--only", "split,station_counts")
    parity = "tests/test_featurize.py::test_same_features_as_the_training_tables"
    assert "1 passed" in run(folder, "-m", "pytest", "-q", parity)  # training and scoring agree
    run(folder, "src/manifest.py", "--write")
    run(folder, "src/train.py", "--out", folder / "models", "--allow-dirty")
    (model,) = (folder / "models" / "model_s").iterdir()
    files = [folder / "parquet" / f"test_{n}.parquet" for n in ("numeric", "categorical")]
    out = folder / "scores.parquet"
    score = ["src/score.py", "--model", model, "--parts", *files, "--out", out]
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


def test_made_up_data_never_replaces_other_data(tmp_path):
    (tmp_path / "parquet").mkdir()
    with pytest.raises(FileExistsError):
        write_data(tmp_path, 10, 10)

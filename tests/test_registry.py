import json
import sys

import numpy as np
import pandas as pd
import pytest

import src.registry as command
from src.features.featurize import FeatureSpec, build_features
from src.model import registry as reg
from src.model.bundle import Bundle, save_bundle
from src.model.working_model import fit

COLUMNS = ["L0_S1_F1", "L3_S32_F2", "L3_S33_F3"]
OK = [{"name": "fine", "value": 1.0, "low": 0.0, "high": 1.0, "ok": True}]
BAD = [{"name": "broken", "value": 2.0, "low": 0.0, "high": 1.0, "ok": False}]


@pytest.fixture(scope="module")
def raw():
    rng = np.random.default_rng(0)
    raw = pd.DataFrame(rng.normal(size=(3_000, 3)), columns=COLUMNS)
    raw.insert(0, "Id", range(3_000))
    raw["Response"] = (rng.random(3_000) < np.where(raw.L0_S1_F1 > 1, 0.3, 0.02)).astype(int)
    return raw


@pytest.fixture(scope="module")
def trained(raw):
    """One model that learned the labels, and one that learned mixed-up labels."""
    spec = FeatureSpec(COLUMNS, COLUMNS[:1], {})
    x, y = build_features(raw, spec), raw.Response.to_numpy()
    mixed = np.random.default_rng(1).permutation(y)
    return spec, {"good": fit(x, y, seeds=(0,)), "mixed": fit(x, mixed, seeds=(0,))}


@pytest.fixture
def models(tmp_path, trained):
    """A models folder with the versions v1, v2, v3 (good) and v4 (mixed-up labels)."""
    spec, fitted = trained
    for v in ("v1", "v2", "v3", "v4"):
        metadata = {
            "name": "m",
            "version": v,
            "legitimacy_class": "part_only",
            "code": {"commit": "abcdef1234", "dirty": False},
            "training": {"parts": 3_000, "t_min": [0.0, 9.0]},
        }
        model = fitted["mixed" if v == "v4" else "good"]
        ranges, reference = {"L0_S1_F1": [-3.0, 3.0]}, {"parts": 3_000}
        save_bundle(
            tmp_path / "m" / v,
            Bundle(model, spec, {"threshold": 0.02}, metadata, ranges, reference),
        )
    return tmp_path


@pytest.fixture
def run(models, monkeypatch, capsys):
    """Run src/registry.py on ``models``; returns what it printed."""

    def call(*args) -> str:
        monkeypatch.setattr(sys, "argv", ["registry.py", "--models", str(models), *map(str, args)])
        command.main()
        return capsys.readouterr().out

    return call


def change_metadata(models, version, **new):
    path = models / "m" / version / "metadata.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **new}))


def test_rollback_walks_back_through_the_models_that_were_in_use(models):
    for v in ("m/v1", "m/v2", "m/v3"):
        reg.promote(models, v, OK, "new")
    assert reg.rollback(models, "bad")["current"] == "m/v2"
    assert reg.rollback(models, "bad too")["current"] == "m/v1"  # not back to v3
    with pytest.raises(reg.RegistryError, match="no earlier model"):
        reg.rollback(models, "again")
    log = reg.read(models)["log"]
    assert [e["action"] for e in log] == ["promote"] * 3 + ["rollback"] * 2
    assert (log[3]["model"], log[3]["replaced"], log[3]["reason"]) == ("m/v2", "m/v3", "bad")


def test_a_rolled_back_model_is_not_a_model_to_go_back_to(models):
    for v in ("m/v1", "m/v2"):
        reg.promote(models, v, OK, "new")
    reg.rollback(models, "v2 is bad")
    reg.promote(models, "m/v3", OK, "fixed")
    assert reg.rollback(models, "v3 is bad")["current"] == "m/v1"


def test_a_failed_check_changes_nothing_unless_forced(models):
    reg.promote(models, "m/v1", OK, "first")
    before = (models / reg.FILE).read_bytes()
    with pytest.raises(reg.RegistryError, match="broken"):
        reg.promote(models, "m/v2", BAD, "new")
    assert (models / reg.FILE).read_bytes() == before
    entry = reg.promote(models, "m/v2", BAD, "known change", force=True)["log"][-1]
    assert entry["forced"] and entry["checks"] == BAD


def test_rollback_refuses_a_damaged_model_and_keeps_the_current_one(models):
    for v in ("m/v1", "m/v2"):
        reg.promote(models, v, OK, "new")
    (models / "m" / "v1" / "scoring.json").write_text("{}")
    with pytest.raises(reg.RegistryError, match="cannot be loaded"):
        reg.rollback(models, "bad")
    assert reg.read(models)["current"] == "m/v2"


def test_compare_stops_unrelated_scores_and_another_scale():
    p = np.random.default_rng(0).beta(1, 100, 20_000)
    assert all(c["ok"] for c in reg.compare(p * 1.2, p))
    assert [c["ok"] for c in reg.compare(np.random.default_rng(1).permutation(p), p)] == [
        False,
        True,
    ]
    assert [c["ok"] for c in reg.compare(p * 4, p)] == [True, False]
    with pytest.raises(reg.RegistryError, match="too few"):
        reg.compare(p[:500], p[:500])


def test_the_command_compares_on_real_scores(run, models, raw, tmp_path):
    parts = tmp_path / "parts.parquet"
    raw.drop(columns="Response").to_parquet(parts)
    assert "before: none" in run("promote", "m/v1", "--reason", "first")
    with pytest.raises(SystemExit, match="give --parts"):
        run("promote", "m/v2", "--reason", "new")
    with pytest.raises(SystemExit, match="riskiest 1% shared"):
        run("promote", "m/v4", "--reason", "new", "--parts", parts)
    assert "in use: m/v2" in run(
        "promote", models / "m" / "v2", "--reason", "new", "--parts", parts
    )
    assert "in use: m/v1 (before: m/v2)" in run("rollback", "--reason", "try it")
    table = run("list")
    assert table.count("in use") == 1 and "abcdef1" in table
    assert [line.split()[1] for line in run("log").splitlines()] == [
        "promote",
        "promote",
        "rollback",
    ]


def test_a_model_that_must_not_be_used_is_refused_even_with_force(run, models):
    change_metadata(models, "v1", legitimacy_class="dataset_conditional")
    with pytest.raises(SystemExit, match="only part_only"):
        run("promote", "m/v1", "--reason", "x", "--force")
    with pytest.raises(SystemExit, match="is not a saved model"):
        run("promote", "m/v9", "--reason", "x", "--force")
    assert not (models / reg.FILE).exists()


def test_uncommitted_code_needs_force(run, models):
    change_metadata(models, "v1", code={"commit": "abcdef1234", "dirty": True})
    with pytest.raises(SystemExit, match="code was committed"):
        run("promote", "m/v1", "--reason", "x")
    run("promote", "m/v1", "--reason", "x", "--force")
    assert "promote, forced" in run("log") and "abcdef1+changes" in run("list")


def test_commands_take_the_current_model_unless_told_otherwise(models):
    with pytest.raises(reg.RegistryError, match="no model is in use"):
        reg.model_folder(models, None)
    reg.promote(models, "m/v2", OK, "first")
    assert reg.model_folder(models, None) == models / "m/v2"
    assert reg.model_folder(models, models / "m" / "v1") == models / "m" / "v1"
    with pytest.raises(reg.RegistryError, match="not a saved model"):
        reg.model_folder(models, models / "m" / "v9")


def test_models_of_experiments_are_not_listed(models):
    (models / "m" / "v3").rename(models / "m" / "copy")
    assert list(reg.saved_models(models)) == ["m/v1", "m/v2", "m/v4"]

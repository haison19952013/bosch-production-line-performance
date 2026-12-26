import json

import numpy as np
import pandas as pd
import pytest

from src.config import CONFIG
from src.features.featurize import FeatureSpec, build_features
from src.manifest import check, describe, sha256_json
from src.model.bundle import Bundle, load_bundle, save_bundle
from src.model.working_model import fit


@pytest.fixture(scope="module")
def parts():
    rng = np.random.default_rng(0)
    n = 4_000
    raw = pd.DataFrame(
        rng.normal(size=(n, 3)), columns=["L0_S1_F1", "L3_S32_F2", "L3_S33_F3"]
    ).mask(rng.random((n, 3)) < 0.4)
    raw["L3_S32_F9"] = rng.choice(["T1", "T2", None], n)
    raw["Response"] = (rng.random(n) < np.where(raw.L3_S32_F9 == "T2", 0.2, 0.02)).astype(int)
    return raw


@pytest.fixture(scope="module")
def bundle(parts):
    numeric = ["L0_S1_F1", "L3_S32_F2", "L3_S33_F3"]
    spec = FeatureSpec(numeric, numeric[:2], {"L3_S32_F9": ["T1", "T2"]})
    model = fit(build_features(parts, spec), parts.Response.to_numpy(), seeds=(0, 1))
    return Bundle(
        model,
        spec,
        {"threshold": 10 / 510},
        {"name": "tiny"},
        {"L0_S1_F1": [-1.5, 2.0]},
        {"parts": 4_000},
    )


def test_a_loaded_model_gives_exactly_the_same_scores(tmp_path, bundle, parts):
    loaded = load_bundle(save_bundle(tmp_path / "models" / "v1", bundle))
    np.testing.assert_array_equal(loaded.predict(parts), bundle.predict(parts))
    assert loaded.spec == bundle.spec and loaded.alert == bundle.alert
    assert loaded.ranges == bundle.ranges and loaded.reference == bundle.reference
    assert loaded.metadata["name"] == "tiny"
    assert [p.name for p in (tmp_path / "models").iterdir()] == ["v1"]


def test_a_saved_model_is_never_overwritten(tmp_path, bundle):
    save_bundle(tmp_path / "v1", bundle)
    with pytest.raises(FileExistsError):
        save_bundle(tmp_path / "v1", bundle)


def test_a_changed_file_is_refused(tmp_path, bundle):
    folder = save_bundle(tmp_path / "v1", bundle)
    scoring = json.loads((folder / "scoring.json").read_text())
    scoring["alert"]["threshold"] = 0.5
    (folder / "scoring.json").write_text(json.dumps(scoring))
    with pytest.raises(ValueError, match="scoring.json"):
        load_bundle(folder)


def test_manifest_names_the_changed_file(tmp_path):
    for name in ("a.parquet", "b.parquet"):
        pd.DataFrame({"Id": [1, 2]}).to_parquet(tmp_path / name)
    names = ("a.parquet", "b.parquet")
    saved = tmp_path / "manifest.json"
    saved.write_text(json.dumps(describe(names, tmp_path)))
    assert check(names, tmp_path, saved)["a.parquet"]["rows"] == 2
    pd.DataFrame({"Id": [1, 3]}).to_parquet(tmp_path / "b.parquet")
    with pytest.raises(ValueError, match="b.parquet") as error:
        check(names, tmp_path, saved)
    assert "a.parquet" not in str(error.value)


def test_config_hash_ignores_key_order():
    assert sha256_json(CONFIG) == sha256_json(dict(reversed(CONFIG.items())))

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import MAX_PARTS, create_app
from src.features.featurize import FeatureSpec, build_features
from src.model.bundle import Bundle
from src.model.working_model import CONFIG, fit

NUMERIC = ["L0_S1_F1", "L3_S32_F2", "L3_S33_F3"]
SPEC = FeatureSpec(NUMERIC, NUMERIC[:2], {"L3_S32_F9": ["T1", "T2"]})


@pytest.fixture(scope="module")
def bundle():
    rng = np.random.default_rng(0)
    n = 3_000
    raw = pd.DataFrame(rng.normal(size=(n, 3)), columns=NUMERIC).mask(rng.random((n, 3)) < 0.4)
    raw["L3_S32_F9"] = rng.choice(["T1", "T2", None], n)
    y = (rng.random(n) < np.where(raw.L3_S32_F9 == "T2", 0.4, 0.01)).astype(int)
    meta = {
        "name": "tiny",
        "version": "v1",
        "legitimacy_class": "part_only",
        "code": {"commit": "abc", "dirty": False},
        "config": CONFIG,
        "training": {"parts": n, "failures": int(y.sum()), "prevalence": float(y.mean())},
    }
    model = fit(build_features(raw, SPEC), y, seeds=(0,))
    return Bundle(model, SPEC, {"threshold": 0.0196}, meta, {c: [-3.0, 3.0] for c in NUMERIC})


@pytest.fixture(scope="module")
def client(bundle):
    return TestClient(create_app(bundle))


def score(client, part: dict) -> dict:
    answer = client.post("/v1/score", json={"parts": [part]})
    assert answer.status_code == 200, answer.text
    return answer.json()["parts"][0]


def errors(client, body, status=422) -> list[dict]:
    answer = client.post("/v1/score", json=body)
    assert answer.status_code == status, answer.text
    return answer.json()["detail"]


def test_health_and_model_name_the_model(client):
    assert client.get("/health").json() == {"status": "ok", "model": "tiny/v1"}
    info = client.get("/v1/model").json()
    assert info["numeric_columns"] == NUMERIC and info["categorical_columns"] == ["L3_S32_F9"]
    assert info["alert_threshold"] == 0.0196 and info["training_parts"] == 3_000


def test_score_gives_probability_alert_and_reason(client):
    risky = {"id": 7, "numeric": {"L3_S32_F2": 0.1}, "categorical": {"L3_S32_F9": "T2"}}
    safe = {"id": 3, "numeric": {"L0_S1_F1": 0.1}}
    answer = client.post("/v1/score", json={"parts": [risky, safe]}).json()
    first, second = answer["parts"]
    assert [first["id"], second["id"]] == [7, 3]
    assert first["alert"] and not second["alert"]
    assert first["top_stations"][0]["station"] == "L3_S32"
    assert answer["model"] == "tiny/v1" and "probability >= 1.96%" in answer["rule"]


def test_a_code_never_seen_in_training_counts_as_missing(client):
    part = {"id": 1, "numeric": {"L3_S32_F2": 0.1}}
    known = score(client, part)
    new = score(client, {**part, "categorical": {"L3_S32_F9": "T99"}})
    assert new["probability"] == known["probability"] and known["warnings"] == []
    (warning,) = new["warnings"]
    assert warning["column"] == "L3_S32_F9" and "'T99'" in warning["message"]


def test_a_value_far_outside_the_training_range_is_scored_with_a_warning(client):
    # the range is -3 to 3, so 9 is one range width outside: the last value without a warning
    assert score(client, {"id": 1, "numeric": {"L0_S1_F1": 9, "L3_S32_F2": -9}})["warnings"] == []
    answer = score(client, {"id": 1, "numeric": {"L0_S1_F1": 5000, "L3_S32_F2": 0.1}})
    assert 0 < answer["probability"] < 1
    (warning,) = answer["warnings"]
    assert warning["column"] == "L0_S1_F1"
    assert warning["message"] == "5000 is far outside the training range (-3 to 3)"


def test_the_answer_counts_what_was_received(client):
    part = {"id": 1, "numeric": {"L0_S1_F1": 0, "L3_S32_F2": 1}, "categorical": {"L3_S32_F9": "T1"}}
    assert score(client, part)["received"] == {"measurements": 2, "codes": 1, "stations": 2}
    assert score(client, {"id": 1})["received"] == {"measurements": 0, "codes": 0, "stations": 0}


@pytest.mark.parametrize("value", [True, False])
def test_yes_or_no_is_not_a_measurement(client, value):
    (e,) = errors(client, {"parts": [{"id": 1, "numeric": {"L0_S1_F1": value}}]})
    assert e["loc"][-1] == "L0_S1_F1" and "not true or false" in e["msg"]


def test_a_model_without_ranges_is_refused(bundle):
    with pytest.raises(ValueError, match="without value ranges"):
        create_app(replace(bundle, ranges={}))


def test_bad_input_names_the_field(client):
    (e,) = errors(client, {"parts": [{"id": 1}, {"id": 2, "numeric": {"L0_S1_F01": 1}}]})
    assert e["loc"] == ["body", "parts", 1, "L0_S1_F01"] and e["msg"] == "unknown column"
    (e,) = errors(client, {"parts": [{"id": 1, "numeric": {"L0_S1_F1": "high"}}]})
    assert e["loc"][-1] == "L0_S1_F1"
    (e,) = errors(client, {"parts": [{"numeric": {}}]})
    assert e["loc"][-1] == "id" and e["msg"] == "Field required"
    (e,) = errors(client, {"parts": [{"id": 1, "numbers": {}}]})
    assert e["loc"][-1] == "numbers"
    (e,) = errors(client, {"parts": [{"id": 1}, {"id": 1}]})
    assert "more than once" in e["msg"]
    (e,) = errors(client, {"parts": []})
    assert e["loc"][-1] == "parts"
    (e,) = errors(client, {"parts": [{"id": i} for i in range(MAX_PARTS + 1)]})
    assert e["loc"][-1] == "parts"


@pytest.mark.parametrize("value", ["NaN", "Infinity", "1e999", "1e60"])
def test_numbers_that_are_not_finite_are_refused(client, value):
    body = '{"parts": [{"id": 1, "numeric": {"L0_S1_F1": VALUE}}]}'.replace("VALUE", value)
    answer = client.post("/v1/score", content=body, headers={"content-type": "application/json"})
    assert answer.status_code == 422 and answer.json()["detail"]

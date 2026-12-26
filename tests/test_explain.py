import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from src.features.featurize import FeatureSpec, build_features
from src.model.explain import station_contributions, top_stations
from src.model.working_model import fit


@pytest.fixture(scope="module")
def fitted():
    """Failures depend on the code at L3_S32 only."""
    rng = np.random.default_rng(0)
    n = 3_000
    numeric = ["L0_S1_F1", "L3_S32_F2", "L3_S33_F3"]
    raw = pd.DataFrame(rng.normal(size=(n, 3)), columns=numeric).mask(rng.random((n, 3)) < 0.4)
    raw["L3_S32_F9"] = rng.choice(["T1", "T2", None], n)
    y = (rng.random(n) < np.where(raw.L3_S32_F9 == "T2", 0.4, 0.01)).astype(int)
    x = build_features(raw, FeatureSpec(numeric, numeric, {"L3_S32_F9": ["T1", "T2"]}))
    return fit(x, y, seeds=(0, 1)), x


def test_contributions_and_constant_add_up_to_the_score(fitted):
    model, x = fitted
    data = xgb.DMatrix(x, enable_categorical=True)
    boosters = [m.get_booster() for m in model.models]
    margin = np.mean([b.predict(data, output_margin=True) for b in boosters], axis=0)
    constant = margin - station_contributions(model, x).sum(axis=1).to_numpy()
    assert np.ptp(constant) < 1e-4


def test_the_station_behind_the_failures_comes_first(fitted):
    model, x = fitted
    risky = x[x.cat_L3_S32_F9 == "T2"].reset_index(drop=True)
    best = top_stations(station_contributions(model, risky))
    assert np.mean([stations[0][0] == "L3_S32" for stations in best]) > 0.95


def test_only_stations_that_raise_the_score_are_listed():
    c = pd.DataFrame([[0.1, 0.5, -0.2, 0.3], [-1, -1, -1, 0.2]], columns=list("abcd"))
    assert top_stations(c, 2) == [[("b", 0.5), ("d", 0.3)], [("d", 0.2)]]

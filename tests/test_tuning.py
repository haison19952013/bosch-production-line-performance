import numpy as np
import pytest
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import clone
from skopt.space import Integer, Real

from src.research.tuning import RatioXGB, bayes_search


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3000, 4)).astype("float32")
    y = (rng.random(3000) < 1 / (1 + np.exp(-(2 * x[:, 0] - 3)))).astype(int)
    x[rng.random(x.shape) < 0.3] = np.nan
    return x, y


def test_weight_follows_the_rows_it_is_fitted_on(data):
    x, y = data
    m = clone(RatioXGB(weight_power=0.5, n_estimators=5, n_jobs=1)).fit(x, y)
    assert m.scale_pos_weight == pytest.approx(((y == 0).sum() / y.sum()) ** 0.5)
    pipe = Pipeline(
        [
            ("sample", RandomUnderSampler(sampling_strategy=1.0, random_state=0)),
            ("model", RatioXGB(n_estimators=5, n_jobs=1)),
        ]
    ).fit(x, y)
    assert pipe["model"].scale_pos_weight == 1.0
    assert len(pipe.predict_proba(x)) == len(x)  # sampling happens in fit only


def test_search_uses_the_given_folds_and_repeats(data):
    x, y = data
    cv = [(np.arange(1000), np.arange(1000, 2000)), (np.arange(2000), np.arange(2000, 3000))]
    space = {"max_depth": Integer(1, 4), "learning_rate": Real(0.01, 0.3, prior="log-uniform")}
    model = RatioXGB(n_estimators=10, n_jobs=1, random_state=0)
    a, b = (bayes_search(model, space, cv, n_iter=8, n_initial=5).fit(x, y) for _ in range(2))
    assert len(a.cv_results_["params"]) == 8
    assert "split1_test_score" in a.cv_results_ and "split2_test_score" not in a.cv_results_
    assert a.best_params_ == b.best_params_

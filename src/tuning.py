"""Hyperparameter search with ``BayesSearchCV`` (scikit-optimize) on given time-ordered folds."""

import numpy as np
from skopt import BayesSearchCV
from skopt.utils import cook_estimator, dimensions_aslist
from xgboost import XGBClassifier


class RatioXGB(XGBClassifier):
    """XGBoost whose failure weight is (passes / failures of the rows it is fitted on) ** power.

    The ratio is not known before the sampler has run, so a fixed ``scale_pos_weight`` cannot be
    searched together with the sampling ratio. ``weight_power`` 0 means no weight, 1 full weight.
    """

    def __init__(self, *, weight_power: float = 1.0, **kwargs):
        self.weight_power = weight_power
        super().__init__(**kwargs)

    def get_xgb_params(self) -> dict:
        params = super().get_xgb_params()
        params.pop("weight_power", None)  # not a parameter of the library itself
        return params

    def fit(self, X, y, **kwargs):
        n_fail = np.sum(y)
        self.scale_pos_weight = float((len(y) - n_fail) / n_fail) ** self.weight_power
        return super().fit(X, y, **kwargs)


def bayes_search(
    estimator, space: dict, cv: list, n_iter: int, n_initial: int, seed: int = 0, n_jobs: int = 1
) -> BayesSearchCV:
    """Unfitted search for the highest mean PR-AUC over the folds in ``cv``.

    ``cv`` is a list of (training rows, evaluation rows). The default of ``BayesSearchCV`` ignores
    time, so it must be given. The first ``n_initial`` settings are random, the later ones are
    proposed by a Gaussian process.

    The process is built here because scikit-optimize 0.10.2 passes it ``n_jobs``, which fails with
    scikit-learn 1.10.
    """
    process = cook_estimator("GP", space=dimensions_aslist(space), random_state=seed)
    return BayesSearchCV(
        estimator,
        space,
        n_iter=n_iter,
        cv=cv,
        scoring="average_precision",
        refit=False,
        random_state=seed,
        n_jobs=n_jobs,
        optimizer_kwargs={"base_estimator": process, "n_initial_points": n_initial},
    )

"""Which training parts carry information? (tested in week 7.7, step 3, not in the XGBoost model)

``pass_rounds`` starts with every failure and a few random passes and adds passes in rounds. Half of
the new ones are those the model of the round before scores highest (hard: they look like failures),
half are random. Its control adds the same number of random passes only.

``noisy_failures`` marks failures that look like noise: models that never saw them, or a copy of
them, score them below the middle pass every time, and their measurements are not unusual either.
"""

from collections.abc import Iterator

import numpy as np
import pandas as pd
import xgboost as xgb

from src.model.calibration import logit
from src.model.working_model import PARAMS
from src.research.forest_features import forest_columns

STEP = 5  # passes per failure in the first set, and added in every round
USUAL_PASSES = 33  # about what the XGBoost model uses


def matrix(x: pd.DataFrame) -> xgb.DMatrix:
    return xgb.DMatrix(x, enable_categorical=True, nthread=PARAMS["n_jobs"])


def fit_rows(
    x: pd.DataFrame, y: np.ndarray, rows: np.ndarray, weight: np.ndarray, seed: int
) -> xgb.Booster:
    """One model with the settings of the XGBoost model on the given rows."""
    model = xgb.XGBClassifier(random_state=seed, enable_categorical=True, **PARAMS)
    return model.fit(x.iloc[rows], y[rows], sample_weight=weight[rows]).get_booster()


def next_passes(
    score: np.ndarray, free: np.ndarray, n: int, hard: bool, rng: np.random.Generator
) -> np.ndarray:
    """``n`` of the ``free`` rows: half of them the highest scores if ``hard``, the rest random."""
    n = min(n, len(free))
    top = free[np.argsort(-score[free], kind="stable")[: n // 2]] if hard else free[:0]
    rest = np.setdiff1d(free, top)
    return np.concatenate([top, rng.choice(rest, n - len(top), replace=False)])


def pass_rounds(
    x: pd.DataFrame,
    y: np.ndarray,
    all_rows: xgb.DMatrix,
    weight: np.ndarray,
    seed: int,
    hard: bool,
    rounds: int,
) -> Iterator[xgb.Booster]:
    """The model after each round; ``all_rows`` is ``matrix(x)``. Copies are not grouped here."""
    rng = np.random.default_rng(seed)
    failures, passes = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    n = STEP * len(failures)
    chosen = rng.choice(passes, min(n, len(passes)), replace=False)
    for r in range(rounds):
        model = fit_rows(x, y, np.concatenate([failures, chosen]), weight, seed)
        yield model
        if r + 1 < rounds:
            free = np.setdiff1d(passes, chosen)
            score = model.predict(all_rows) if hard else np.zeros(len(y))
            chosen = np.concatenate([chosen, next_passes(score, free, n, hard, rng)])


def stop_round(means: list[float], patience: int = 2) -> int:
    """Position of the best round, looking no further than ``patience`` rounds without a gain."""
    best = 0
    for i, m in enumerate(means):
        if m > means[best]:
            best = i
        elif i - best >= patience:
            break
    return best


def shift_to_rate(p: np.ndarray, own: np.ndarray, own_weight: np.ndarray, rate: float):
    """``p`` with its odds multiplied so that the training parts ``own`` average ``rate``.

    Hard passes and lighter failures change the class mix unevenly, so the correction of the XGBoost
    model for its random draw does not apply. The XGBoost model has the same property: on its
    training parts the mean is the rate.
    """
    low, high = -20.0, 20.0
    for _ in range(60):
        middle = (low + high) / 2
        mean = np.average(1 / (1 + np.exp(-(logit(own) + middle))), weights=own_weight)
        low, high = (middle, high) if mean < rate else (low, middle)
    return 1 / (1 + np.exp(-(logit(p) + low)))


def unseen_ranks(
    x: pd.DataFrame, y: np.ndarray, start: np.ndarray, repeats: int = 3, folds: int = 5
) -> np.ndarray:
    """Per failure (rows) and repeat: the share of passes with a lower score, both unseen.

    Parts with the same ``start`` (copies) are always held out together.
    """
    failures = np.flatnonzero(y == 1)
    out = np.full((len(y), repeats), np.nan)
    group = pd.factorize(start)[0]
    for r in range(repeats):
        rng = np.random.default_rng(r)
        part = rng.permutation(group.max() + 1)[group] % folds
        for k in range(folds):
            f, p = (np.flatnonzero((y == v) & (part != k)) for v in (1, 0))
            p = rng.choice(p, min(USUAL_PASSES * len(f), len(p)), replace=False)
            model = fit_rows(x, y, np.concatenate([f, p]), np.ones(len(y)), r)
            held = np.flatnonzero(part == k)
            score = model.predict(matrix(x.iloc[held]))
            passes = np.sort(score[y[held] == 0])
            out[held, r] = np.searchsorted(passes, score) / len(passes)
    return out[failures]


def noisy_failures(x: pd.DataFrame, y: np.ndarray, start: np.ndarray) -> np.ndarray:
    """True for failures below the middle pass in every repeat and less unusual than most."""
    failures = np.flatnonzero(y == 1)
    unusual = forest_columns(x, y, start, x.iloc[:1])[0].forest_pass_all.to_numpy()[failures]
    noisy = np.zeros(len(y), dtype=bool)
    low = (unseen_ranks(x, y, start) < 0.5).all(axis=1)
    noisy[failures[low & (unusual < np.median(unusual))]] = True
    return noisy


def lighter(y: np.ndarray, rows: np.ndarray, weight: float) -> np.ndarray:
    """Sample weights: 1, but ``weight`` for ``rows``."""
    out = np.ones(len(y))
    out[rows] = weight
    return out


def random_failures(y: np.ndarray, n: int) -> np.ndarray:
    """The control of ``noisy_failures``: the same number of failures, at random."""
    out = np.zeros(len(y), dtype=bool)
    out[np.random.default_rng(0).choice(np.flatnonzero(y == 1), n, replace=False)] = True
    return out

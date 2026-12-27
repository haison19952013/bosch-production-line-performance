import numpy as np
import pandas as pd
import pytest

from src.research import significant
from src.research.significant import (
    matrix,
    next_passes,
    noisy_failures,
    pass_rounds,
    random_failures,
    shift_to_rate,
    stop_round,
    unseen_ranks,
)


@pytest.fixture(autouse=True)
def small_models(monkeypatch):
    monkeypatch.setattr(significant, "PARAMS", {"n_estimators": 10, "max_depth": 2, "n_jobs": 1})


def parts(n=2_000):
    rng = np.random.default_rng(0)
    y = (rng.random(n) < 0.05).astype(int)
    return pd.DataFrame({"a": rng.normal(size=n) + 3 * y, "b": rng.normal(size=n)}), y


def test_half_of_the_new_passes_are_the_highest_scores():
    score = np.arange(100.0)
    free = np.arange(50)  # the higher scores 50 to 99 are taken already
    new = next_passes(score, free, 20, True, np.random.default_rng(0))
    assert set(new[:10]) == set(range(40, 50))
    assert len(set(new)) == 20 and set(new) <= set(free)
    assert len(next_passes(score, free, 80, True, np.random.default_rng(0))) == 50


@pytest.mark.parametrize("hard", [True, False])
def test_rounds_keep_every_failure_and_add_new_passes(monkeypatch, hard):
    x, y = parts()
    seen, real = [], significant.fit_rows

    def spy(x, y, rows, weight, seed):
        seen.append(set(rows))
        assert len(rows) == len(set(rows))
        return real(x, y, rows, weight, seed)

    monkeypatch.setattr(significant, "fit_rows", spy)
    assert len(list(pass_rounds(x, y, matrix(x), np.ones(len(y)), 0, hard, 3))) == 3
    for r, rows in enumerate(seen):
        assert set(np.flatnonzero(y)) <= rows
        assert len(rows) == y.sum() * (1 + 5 * (r + 1))
    assert seen[0] < seen[1] < seen[2]


def test_stops_after_two_rounds_without_a_gain():
    assert stop_round([1, 2, 1.5, 1.8, 9]) == 1
    assert stop_round([1, 2, 1.5, 3, 2]) == 3
    assert stop_round([3, 2, 1]) == 0


def test_shift_gives_the_wanted_mean_and_keeps_the_order():
    p = np.linspace(0.01, 0.9, 50)
    weight = np.linspace(1, 3, 50)
    q = shift_to_rate(p, p, weight, 0.006)
    assert np.average(q, weights=weight) == pytest.approx(0.006, rel=1e-6)
    assert (np.diff(q) > 0).all()


def test_ranks_come_from_models_that_did_not_see_the_part_or_a_copy(monkeypatch):
    x, y = parts()
    start = np.repeat(np.arange(len(y) // 2), 2)
    fits, real_fit, real_matrix = [], significant.fit_rows, significant.matrix

    def fit_spy(x, y, rows, weight, seed):
        fits.append({start[i] for i in rows})
        return real_fit(x, y, rows, weight, seed)

    def matrix_spy(x):
        assert not fits[-1] & {start[i] for i in x.index}
        return real_matrix(x)

    monkeypatch.setattr(significant, "fit_rows", fit_spy)
    monkeypatch.setattr(significant, "matrix", matrix_spy)
    ranks = unseen_ranks(x, y, start)
    assert len(fits) == 15 and ranks.shape == (y.sum(), 3)
    assert ranks.min() >= 0 and ranks.max() <= 1 and ranks.mean() > 0.9


def test_failures_that_look_like_passes_are_noise():
    x, y = parts()
    fake = np.flatnonzero(y == 1)[:40]
    x.loc[fake, "a"] -= 3  # drawn like a pass
    noisy = noisy_failures(x.rename(columns={"b": "cnt_b"}), y, np.arange(len(y)))
    assert noisy.sum() >= 5 and noisy[fake].sum() >= 0.9 * noisy.sum()
    control = random_failures(y, noisy.sum())
    assert control.sum() == noisy.sum() and (y[control] == 1).all()

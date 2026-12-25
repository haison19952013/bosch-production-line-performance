import numpy as np
import pandas as pd

from src.research.route_encoding import SMOOTHING, _fold_of, route_failure_rate

IDS = np.arange(1, 401)
PATH = pd.Series(np.where(IDS % 3 == 0, "a", "b"), index=IDS)
Y = pd.Series((IDS % 7 == 0).astype(int), index=IDS)
TRAIN, LATER = IDS[:300], IDS[300:]


def test_training_row_does_not_see_its_own_fold():
    before = route_failure_rate(PATH, Y, TRAIN, TRAIN, own=True)
    flipped = Y.copy()
    flipped.loc[5] = 1 - flipped.loc[5]
    after = route_failure_rate(PATH, flipped, TRAIN, TRAIN, own=True)
    # only the overall prior moves for rows in the same fold, by one label in 300
    prior_shift = SMOOTHING / 300 / (0 + SMOOTHING)
    assert abs(after[4] - before[4]) < prior_shift
    other = (_fold_of(TRAIN) != _fold_of([5])[0]) & (PATH.loc[TRAIN] == PATH.loc[5]).to_numpy()
    assert (after[other] > before[other]).all()


def test_evaluation_labels_are_never_used():
    changed = Y.copy()
    changed.loc[LATER] = 1
    np.testing.assert_array_equal(
        route_failure_rate(PATH, Y, TRAIN, LATER, own=False),
        route_failure_rate(PATH, changed, TRAIN, LATER, own=False),
    )


def test_unseen_route_gets_the_overall_rate():
    path = PATH.copy()
    path.loc[400] = "new"
    got = route_failure_rate(path, Y, TRAIN, np.array([400]), own=False)
    assert np.isclose(got[0], Y.loc[TRAIN].mean())

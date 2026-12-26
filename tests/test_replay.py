import numpy as np
import pytest

from src.research.replay import Policy, Stream, cost, gate_opens, monitor_warns, replay

N, SIZE = 8, 4_000


@pytest.fixture
def stream():
    """The first model ranks at random from batch 2 on; every later model is good."""
    rng = np.random.default_rng(0)
    batch = np.repeat(np.arange(N), SIZE)
    t = np.arange(N * SIZE, dtype=float)
    y = (rng.random(len(t)) < 0.05).astype(int)
    good = np.where(y == 1, 0.4, 0.03) * rng.uniform(0.9, 1.1, len(t))
    p = np.tile(good, (N, 1))
    p[0, batch >= 2] = 0.05
    now = np.arange(N) * float(SIZE)
    warned = np.zeros((N, N), dtype=bool)
    return Stream(batch, t, y, now, 100.0, p, p >= 0.2, warned)


def test_schedules(stream):
    assert replay(stream, Policy())[0].tolist() == [0] * N
    assert replay(stream, Policy(every=3))[0].tolist() == [0, 0, 0, 3, 3, 3, 6, 6]
    assert replay(stream, Policy(every=1))[0].tolist() == list(range(N))


def test_a_warning_brings_one_new_model_and_not_one_per_batch(stream):
    used, why = replay(stream, Policy(on_warning=True))
    assert used.tolist() == [0, 0, 0, 3, 3, 3, 3, 3]  # bad from batch 2, results known at 3
    assert why == ["", "", "", "results", "", "", "", ""]
    stream.warned[3, 5] = True
    assert replay(stream, Policy(on_warning=True))[0].tolist() == [0, 0, 0, 3, 3, 3, 6, 6]


def test_the_gate_needs_a_newer_model_that_did_better(stream):
    assert not gate_opens(stream, 1, 0)  # no newer model has been tried yet
    assert gate_opens(stream, 3, 0)
    assert not gate_opens(stream, 6, 3)  # equally good is not better
    assert replay(stream, Policy(every=1, gate=True))[0].tolist() == [0, 0, 0, 3, 3, 3, 3, 3]


def test_decisions_never_use_labels_that_are_not_known_yet(stream):
    """Changing every label unknown at the start of batch 4 must change nothing up to there."""
    before = [replay(stream, p)[0][:5].tolist() for p in POLICIES]
    unknown = stream.t_max >= stream.now[4] - stream.delay
    stream.y = np.where(unknown, 1 - stream.y, stream.y)
    assert [replay(stream, p)[0][:5].tolist() for p in POLICIES] == before
    assert monitor_warns(stream, 4, 0) == "results"


def test_no_model_is_used_before_it_exists(stream):
    stream.p[np.arange(N)[:, None] > stream.batch] = np.nan  # as in the saved scores
    for policy in POLICIES:
        used, _ = replay(stream, policy)
        assert (used <= np.arange(N)).all()
        assert not np.isnan(stream.p[used[stream.batch], np.arange(N * SIZE)]).any()


POLICIES = [
    Policy(),
    Policy(every=2),
    Policy(on_warning=True),
    Policy(on_warning=True, gate=True),
    Policy(every=1, gate=True),
]


def test_cost():
    y, alert = np.array([1, 1, 0, 0]), np.array([True, False, True, False])
    assert cost(y, alert) == 510

import subprocess

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import matthews_corrcoef

from src.my_dirs import ROOT
from src.research import final_run as fr
from src.splits import TEST, VALID, assign_time_split


@pytest.fixture
def tl():
    """20,000 parts, 5% failures, on the line for 1 to 60 time units."""
    rng = np.random.default_rng(0)
    t_min = pd.Series(rng.integers(0, 1000, 20_000).astype(float))
    t_min[:5] = np.nan
    return pd.DataFrame(
        {
            "Id": np.arange(20_000),
            "Response": (rng.random(20_000) < 0.05).astype(int),
            "t_min": t_min,
            "t_max": t_min + rng.integers(1, 60, 20_000),
            "split": assign_time_split(t_min),
        }
    )


def test_the_rehearsal_never_holds_a_test_part(tl):
    period = fr.make_period(tl, VALID, 500)
    assert set(period.parts.split) == {"train", "valid"}
    assert (period.parts.split[period.batch >= 0] == "valid").all()


def test_the_first_model_of_the_final_test_knows_no_test_part(tl):
    period = fr.make_period(tl, TEST, 500)
    known = period.parts[period.known(0)]
    assert set(known.split) == {"train", "valid"}
    assert known.t_max.max() < tl.t_min[tl.split == "valid"].max() - period.delay


def test_every_part_is_scored_once_and_never_by_a_model_that_knows_its_result(tl):
    period = fr.make_period(tl, TEST, 500)
    assert (period.batch >= 0).sum() == (tl.split == TEST).sum()
    assert len(period.now) == 8 and (np.diff(period.now) > 0).all()
    for i in range(len(period.now)):
        assert not (period.known(i) & (period.batch >= i)).any()
    assert period.known(7).sum() > period.known(0).sum()


def test_the_shift_does_not_depend_on_results_that_are_not_known_yet(tl):
    period = fr.make_period(tl, TEST, 500)
    p = np.random.default_rng(1).uniform(0.01, 0.2, (period.batch >= 0).sum())
    before = fr.shifted(period, p)
    unknown = ~period.known(3)
    period.parts.loc[unknown, "Response"] = 1 - period.parts.Response[unknown]
    early = period.batch[period.batch >= 0] <= 3
    after = fr.shifted(period, p)
    assert np.array_equal(before[early], after[early])
    assert not np.array_equal(before[~early], after[~early])


def test_numbers():
    y = np.array([1, 1, 0, 0, 0, 0])
    alert = np.array([True, False, True, False, False, False])
    assert fr.outcomes(y, alert) == (1, 1, 1, 3)
    assert fr.relative_cost(y, alert) == pytest.approx((10 + 500) / 1000)
    assert fr.mcc(y, alert) == pytest.approx(matthews_corrcoef(y, alert))
    assert fr.mcc(y, np.zeros(6, bool)) == 0


def test_resamples_are_shared_and_periods_are_wider_when_failures_come_in_bursts():
    rng = np.random.default_rng(0)
    t = np.arange(4000.0)
    y = ((t // 200 == 3) & (rng.random(4000) < 0.5)).astype(int) | (rng.random(4000) < 0.02)
    p = np.where(y == 1, 0.5, 0.1) * rng.random(4000)
    p[(t // 200) != 3] = rng.random(((t // 200) != 3).sum()) * 0.3
    models = {"a": (p, p > 0.2), "b": (p.copy(), p > 0.2)}
    parts, periods = (fr.resamples(y, models, t, k, reps=200) for k in ("parts", "periods"))
    assert np.array_equal(parts["a", "pr_auc"], parts["b", "pr_auc"])
    assert np.ptp(periods["a", "pr_auc"]) > np.ptp(parts["a", "pr_auc"])
    both = [parts["a", "pr_auc"], periods["a", "pr_auc"]]
    assert fr.wider(both) == tuple(np.quantile(both[1], [0.025, 0.975]))


def test_the_lock_needs_an_approval_and_the_approved_code(tmp_path):
    protocol = tmp_path / "protocol.md"
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    commit = f"**Code commit:** `{head}`\n"
    protocol.write_text("**Status: waiting for approval**\n" + commit)
    with pytest.raises(SystemExit, match="not approved"):
        fr.check_lock(protocol)
    protocol.write_text("**Status: approved, 1 January**\n")
    with pytest.raises(SystemExit, match="names no code commit"):
        fr.check_lock(protocol)
    protocol.write_text("**Status: approved, 1 January**\n**Code commit:** `" + "0" * 40 + "`\n")
    with pytest.raises(SystemExit, match="differ"):
        fr.check_lock(protocol)

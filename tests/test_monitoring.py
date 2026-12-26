import json

import numpy as np
import pandas as pd
import pytest

from src.features.featurize import FeatureSpec, build_features
from src.features.parts import BadPartsError, read_results
from src.model import monitoring as m
from src.model.operating_point import recent_failure_rate

STATIONS = ["L0_S1", "L3_S32", "L3_S33"]
CUT = 10 / 510


def make_rows(n: int, seed: int) -> pd.DataFrame:
    """Parts that visit S1 or not and always S33, with 1% alerts."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "route": rng.choice([0b100, 0b101], n),
            "strange": rng.random(n) < 0.0005,
            "unknown_code": False,
            "p": np.where(rng.random(n) < 0.01, 0.2, 0.004),
        }
    )


@pytest.fixture(scope="module")
def reference():
    rows = make_rows(25 * m.BATCH_PARTS, 0)
    bins = (["c"], [np.array([0.0, 1.0])], np.array([[500, 500, 500, *[0] * 7]]))
    made = m.build_reference(rows, np.arange(len(rows)), STATIONS, bins, CUT)
    return json.loads(json.dumps(made))  # as it comes back from the saved model


def warnings(rows, reference):
    return [c.name for c in m.check_batch(rows, reference, CUT) if c.status == "warn"]


def test_quiet_on_parts_like_the_training_parts(reference):
    rows = make_rows(12_000, 1)
    assert reference["batches"] == 25
    assert {c.status for c in m.check_batch(rows, reference, CUT)} == {"ok"}
    assert reference["routes"] == [0b100, 0b101]


def test_each_fault_gives_its_own_warning(reference):
    rows = make_rows(12_000, 1)
    lost = rows.assign(route=rows.route & ~0b100)  # S33 sends nothing
    assert warnings(lost, reference) == ["new routes"]
    assert [s["station"] for s in m.unusual_stations(lost, reference)] == ["L3_S33"]
    some = np.arange(len(rows)) < 200
    assert warnings(rows.assign(strange=some), reference) == ["strange numbers"]
    assert warnings(rows.assign(unknown_code=some), reference) == ["unknown codes"]
    assert warnings(rows.assign(p=0.003), reference) == ["mean probability", "alert rate"]


def test_no_warning_without_enough_parts_or_history(reference):
    lost = make_rows(12_000, 1).assign(route=0)
    assert {c.status for c in m.check_batch(lost.head(9_999), reference, CUT)} == {"skipped"}
    short = {**reference, "batches": m.MIN_BATCHES - 1}
    assert {c.status for c in m.check_batch(lost, short, CUT)} == {"skipped"}


def test_describe_finds_routes_strange_numbers_and_unknown_codes():
    numeric = ["L0_S1_F1", "L3_S32_F2", "L3_S33_F3"]
    spec = FeatureSpec(numeric, numeric, {"L3_S32_F9": ["T1", "T2"]})
    parts = pd.DataFrame(
        {
            "Id": [7, 8, 9],
            "L0_S1_F1": [0.5, np.nan, np.nan],
            "L3_S32_F2": [np.nan, 2.1, 1.9],  # the range is 0 to 1, so 2 is the last normal value
            "L3_S33_F3": [0.1, np.nan, 0.1],
            "L3_S32_F9": ["T1", "T9", None],
        }
    )
    ranges = dict.fromkeys(numeric, [0.0, 1.0])
    rows = m.describe(parts, build_features(parts, spec), spec, ranges)
    assert rows.Id.tolist() == [7, 8, 9]
    assert rows.route.tolist() == [0b101, 0b010, 0b110]
    assert rows.strange.tolist() == [False, True, False]
    assert rows.unknown_code.tolist() == [False, True, False]


def test_psi_and_ks_are_zero_for_equal_shares_and_find_the_moved_column():
    a = np.array([[1000] * m.N_BINS, [1000] * m.N_BINS])
    b = np.array([[1000] * m.N_BINS, [0] * 5 + [2000] * 5])
    assert m.psi(a, a).tolist() == [0, 0] and m.ks(a, a).tolist() == [0, 0]
    assert m.psi(a, b)[0] == 0 and m.psi(a, b)[1] > 0.25
    assert m.ks(a, b)[1] == pytest.approx(0.5, abs=0.001)
    reference = {"columns": {"x": {"counts": a[0]}, "y": {"counts": a[1]}}}
    assert m.moved_columns(b, reference, top=1)[0]["column"] == "y"


def test_bins_count_every_value_once():
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=5_000), "b": 1.0, "c": np.nan})
    x.loc[:99, "a"] = np.nan
    counts = m.count_bins(x, list(x), m.fit_edges(x, list(x)))
    assert counts.sum(axis=1).tolist() == [4_900, 5_000, 0]
    assert counts[0].min() >= 480  # deciles


def results(rate: float, n: int = 40_000, seed: int = 0):
    """Labels at ``rate`` times the predicted probabilities."""
    rng = np.random.default_rng(seed)
    p = np.where(rng.random(n) < 0.01, 0.2, 0.004)
    return (rng.random(n) < rate * p).astype(int), p, np.arange(n)


def test_results_warn_only_when_real_failures_differ_clearly():
    assert [c.status for c in m.check_results(*results(1.0))] == ["ok", "ok"]
    assert m.check_results(*results(3.0))[0].status == "warn"
    assert m.check_results(*results(0.4, 200_000))[0].status == "warn"
    y, p, t = results(1.0)
    assert m.check_results(y, 0.006 * p / p, t)[1].status == "warn"  # no ranking left
    few = m.check_results(y[:1000], p[:1000], t[:1000])
    assert {c.status for c in few} == {"skipped"}


def test_results_use_the_newest_parts_whatever_the_row_order():
    y0, p0, _ = results(1.0)
    y1, p1, _ = results(3.0, seed=1)
    y, p, t = np.r_[y0, y1], np.r_[p0, p1], np.arange(80_000)
    mix = np.random.default_rng(0).permutation(len(y))
    assert m.check_results(y[mix], p[mix], t[mix])[0] == m.check_results(y, p, t)[0]
    assert m.check_results(y, p, t)[0].status == "warn"
    assert m.check_results(y, p, -t)[0].status == "ok"


def test_exact_intervals():
    assert m.poisson_interval(100) == pytest.approx((81.36, 121.63), abs=0.01)
    assert m.share_interval(0, 10) == pytest.approx((0, 0.3085), abs=1e-4)
    assert m.share_interval(10, 10)[1] == 1


def test_results_file_is_checked(tmp_path):
    path = tmp_path / "r.parquet"
    good = pd.DataFrame(
        {"Id": [1, 2, 3, 4], "Response": [1, 1, 0, 0], "t_max": [4.0, 1.0, 2.0, 3.0]}
    )
    good.to_parquet(path)
    assert recent_failure_rate(read_results(path), window=2) == 0.5
    assert recent_failure_rate(read_results(path), window=3) == pytest.approx(1 / 3)
    for bad, message in [
        (good.drop(columns="t_max"), "no column t_max"),
        (good.head(0), "no parts"),
        (good.assign(t_max=[1, None, 2, 3]), "empty values"),
        (good.assign(Response=2), "other than 0 and 1"),
        (good.assign(Id=1), "more than once"),
    ]:
        bad.to_parquet(path)
        with pytest.raises(BadPartsError, match=message):
            read_results(path)
    with pytest.raises(BadPartsError, match="does not exist"):
        read_results(tmp_path / "none.parquet")

import sys

import numpy as np
import pandas as pd
import pytest

from src import score
from src.features.featurize import FeatureSpec, build_features
from src.features.parts import BadPartsError, iter_parts, parts_from_records
from src.model import operating_point as op
from src.model.bundle import Bundle, save_bundle
from src.model.working_model import fit

NUMERIC = ["L0_S1_F1", "L3_S32_F2", "L3_S33_F3"]
SPEC = FeatureSpec(NUMERIC, NUMERIC[:2], {"L3_S32_F9": ["T1", "T2"]})


@pytest.fixture(scope="module")
def raw():
    rng = np.random.default_rng(0)
    n = 3_000
    df = pd.DataFrame(rng.normal(size=(n, 3)), columns=NUMERIC).mask(rng.random((n, 3)) < 0.4)
    df["L3_S32_F9"] = rng.choice(["T1", "T2", None], n)
    df.insert(0, "Id", rng.permutation(n) + 10)
    return df


@pytest.fixture(scope="module")
def model(raw, tmp_path_factory):
    y = (np.random.default_rng(1).random(len(raw)) < np.where(raw.L3_S32_F9 == "T2", 0.2, 0.02)) * 1
    fitted = fit(build_features(raw, SPEC), y, seeds=(0,))
    meta = {"name": "tiny", "version": "v1"}
    folder = tmp_path_factory.mktemp("models") / "v1"
    return save_bundle(folder, Bundle(fitted, SPEC, {"threshold": 10 / 510}, meta))


@pytest.fixture
def files(raw, tmp_path):
    """Numeric and categorical file; the second one in another row order."""
    a, b = tmp_path / "numeric.parquet", tmp_path / "categorical.parquet"
    raw[["Id", *NUMERIC]].to_parquet(a, index=False)
    raw[["Id", "L3_S32_F9"]].sort_values("Id").to_parquet(b, index=False)
    return [a, b]


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["score.py", *map(str, args)])
    score.main()


def test_scores_equal_the_model_and_do_not_depend_on_the_batch_size(files, raw, model):
    bundle = score.load_bundle(model)
    out = score.score_files(files, bundle, None)
    assert out.Id.tolist() == raw.Id.tolist()
    np.testing.assert_array_equal(out.probability, bundle.predict(raw))
    assert (out.alert == (out.probability >= 10 / 510)).all()
    assert out.model.unique().tolist() == ["tiny/v1"]
    small = pd.concat(list(iter_parts(files, SPEC, batch_size=700)), ignore_index=True)
    pd.testing.assert_frame_equal(small, pd.concat(iter_parts(files, SPEC)), check_exact=True)


def test_command_writes_once_and_keeps_an_existing_file(files, model, tmp_path, monkeypatch):
    out = tmp_path / "out" / "scores.parquet"
    args = ["--model", model, "--parts", *files, "--out", out]
    run(monkeypatch, *args)
    assert len(pd.read_parquet(out)) == 3_000
    assert [p.name for p in out.parent.iterdir()] == ["scores.parquet"]
    with pytest.raises(SystemExit, match="--overwrite"):
        run(monkeypatch, *args)
    run(monkeypatch, *args, "--overwrite")
    with pytest.raises(SystemExit, match="input files"):
        run(monkeypatch, "--model", model, "--parts", *files, "--out", files[0], "--overwrite")


def test_command_stops_on_bad_input_and_writes_nothing(files, model, tmp_path, monkeypatch):
    out = tmp_path / "scores.parquet"
    with pytest.raises(SystemExit) as error:
        run(monkeypatch, "--model", model, "--parts", files[0], "--out", out)
    assert "L3_S32_F9" in error.value.code  # text as exit code: printed, and the code is 1
    assert not out.exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.drop(columns="L3_S33_F3"), "1 columns are missing: L3_S33_F3"),
        (lambda d: d.drop(columns="Id"), "no whole-number column Id"),
        (lambda d: pd.concat([d, d.head(1)]), "same Id more than once"),
        (lambda d: d.iloc[1:], "hold different parts"),
        (lambda d: d.iloc[:0], "has no parts"),
        (lambda d: d.assign(L0_S1_F1="a"), "wrong type: L0_S1_F1"),
        (lambda d: d.assign(L0_S1_F1=np.inf), "infinite values in L0_S1_F1"),
        (lambda d: d.assign(L3_S32_F9="T1"), "in more than one file: L3_S32_F9"),
    ],
)
def test_bad_files_are_refused_with_a_reason(files, change, message):
    change(pd.read_parquet(files[0])).to_parquet(files[0], index=False)
    with pytest.raises(BadPartsError, match=message):
        list(iter_parts(files, SPEC))


def test_a_file_that_is_missing_or_not_parquet(files, tmp_path):
    with pytest.raises(BadPartsError, match="does not exist"):
        list(iter_parts([tmp_path / "none.parquet"], SPEC))
    files[0].write_text("Id,L0_S1_F1\n1,2\n")
    with pytest.raises(BadPartsError, match="not a Parquet file"):
        list(iter_parts(files, SPEC))


def test_alert_rule_shifts_only_large_batches_with_a_known_rate():
    p = np.random.default_rng(0).beta(0.5, 60, op.MIN_SHIFT_PARTS)
    same, flag, rule = op.alerts(p, 0.02)
    assert (same == p).all() and (flag == (p >= 0.02)).all() and "no recent failure rate" in rule
    shifted, flag, rule = op.alerts(p, 0.02, 0.004)
    assert shifted.mean() == pytest.approx(0.004) and "0.400%" in rule
    assert flag.sum() < (p >= 0.02).sum()
    same, _, rule = op.alerts(p[:-1], 0.02, 0.004)
    assert (same == p[:-1]).all() and "fewer than 10,000" in rule


def as_records(raw):
    """What a client sends: only the measured values."""
    return [
        (
            int(row.Id),
            {c: float(row[c]) for c in NUMERIC if pd.notna(row[c])},
            {"L3_S32_F9": row.L3_S32_F9} if pd.notna(row.L3_S32_F9) else {},
        )
        for _, row in raw.iterrows()
    ]


def test_parts_sent_as_records_get_the_same_scores_as_a_file(raw, model):
    bundle = score.load_bundle(model)
    some = raw.head(200)
    batch = parts_from_records(as_records(some), SPEC)
    np.testing.assert_array_equal(bundle.predict(batch), bundle.predict(some))
    single = [bundle.predict(parts_from_records([r], SPEC))[0] for r in as_records(some.head(20))]
    np.testing.assert_array_equal(single, bundle.predict(some)[:20])


@pytest.mark.parametrize(
    ("records", "message"),
    [
        ([(1, {"L0_S1_F1": 1.0}, {}), (1, {}, {})], "more than once"),
        ([(1, {"L0_S1_F01": 1.0}, {})], "part 1 has unknown columns: L0_S1_F01"),
        ([(1, {}, {"L0_S1_F1": "T1"})], "unknown columns: L0_S1_F1"),
        ([(1, {"L0_S1_F1": 1e60}, {})], "infinite"),
    ],
)
def test_bad_records_are_refused_with_a_reason(records, message):
    with pytest.raises(BadPartsError, match=message):
        parts_from_records(records, SPEC)

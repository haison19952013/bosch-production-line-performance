import pytest

from src.build import STEPS, Step, dependency_errors, main, needs_run, select_steps


def test_steps_are_in_dependency_order():
    assert dependency_errors(STEPS) == []


def test_dependency_errors_catch_a_wrong_order(tmp_path):
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    first = Step("first", tmp_path / "first.py", inputs=(), outputs=(a,))
    second = Step("second", tmp_path / "second.py", inputs=(a,), outputs=(b,))
    assert dependency_errors((first, second)) == []
    assert len(dependency_errors((second, first))) == 1


def test_every_step_script_exists():
    for s in STEPS:
        assert s.script.is_file(), s.script


def test_default_leaves_out_csv_conversion():
    names = [s.name for s in select_steps(None, from_csv=False)]
    assert "convert" not in names
    assert [s.name for s in select_steps(None, from_csv=True)] == ["convert", *names]


def test_only_runs_named_steps_in_dependency_order():
    assert [s.name for s in select_steps(["sample", "split"], from_csv=False)] == [
        "split",
        "sample",
    ]


def test_unknown_step_is_rejected():
    with pytest.raises(ValueError):
        select_steps(["nope"], from_csv=False)


def test_needs_run_when_an_output_is_missing_or_forced(tmp_path):
    out = tmp_path / "x.parquet"
    s = Step("x", tmp_path / "x.py", inputs=(), outputs=(out,))
    assert needs_run(s, force=False)
    out.write_bytes(b"")
    assert not needs_run(s, force=False)
    assert needs_run(s, force=True)


def test_list_prints_the_order_and_runs_nothing(capsys):
    assert main(["--list", "--only", "sample,split"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert "split" in lines[0] and "sample" in lines[1]


def test_unknown_step_on_the_command_line_exits_2():
    assert main(["--list", "--only", "nope"]) == 2

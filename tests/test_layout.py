"""The structure of ``src/``: every import resolves, and the product never uses research code."""

import ast
import sys
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path

import pytest

from src.my_dirs import ROOT, SCRIPTS, TESTS

FILES = [*(ROOT / "src").rglob("*.py"), *SCRIPTS.rglob("*.py"), *TESTS.glob("*.py")]
BASICS = {"config", "my_dirs", "splits", "metrics", "manifest"}
# what each group of src/ may import from src/
ALLOWED = {
    "basics": BASICS,
    "features": BASICS | {"features"},
    "model": BASICS | {"features", "model"},
    "research": BASICS | {"features", "model", "research"},
    "commands": BASICS | {"features", "model"},  # build.py, train.py, score.py: run by path
}


def imports(path: Path) -> list[tuple[str, ast.ImportFrom | ast.Import]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "src":
            out += [(n.module, n)]
        elif isinstance(n, ast.Import):
            out += [(a.name, n) for a in n.names if a.name.split(".")[0] == "src"]
    return out


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_every_name_taken_from_src_exists(path):
    """Scripts have no tests of their own, so this is what catches a broken import in them."""
    alias = {}
    for module, node in imports(path):
        loaded = import_module(module)
        for a in node.names if isinstance(node, ast.ImportFrom) else []:
            if not hasattr(loaded, a.name):
                assert find_spec(f"{module}.{a.name}"), f"{module} has no {a.name}"
            if isinstance(found := getattr(loaded, a.name, None), type(ast)):
                alias[a.asname or a.name] = found
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in alias:
            assert hasattr(alias[n.value.id], n.attr), f"{n.value.id}.{n.attr} does not exist"


def test_imports_point_one_way():
    wrong = []
    for path in (ROOT / "src").rglob("*.py"):
        parts = path.relative_to(ROOT / "src").with_suffix("").parts
        group = parts[0] if len(parts) > 1 else "basics" if parts[0] in BASICS else "commands"
        for module, _ in imports(path):
            if module.split(".")[1] not in ALLOWED[group]:
                wrong.append(f"{path.relative_to(ROOT).as_posix()} imports {module}")
    assert not wrong


def test_no_name_in_src_hides_a_standard_module():
    """Running a file by path puts ``src/`` first on the path, so ``src/http.py`` would break it."""
    names = {p.stem for p in (ROOT / "src").iterdir()}
    assert names & set(sys.stdlib_module_names) == set()

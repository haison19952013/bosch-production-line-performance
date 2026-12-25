"""Project directories. Import from here instead of hard-coding paths."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "data"
PARQUET = DATA / "parquet"
DOCS = ROOT / "docs"
CONFIGS = ROOT / "configs"  # model settings
MODELS = ROOT / "models"  # trained models, git-ignored
DOCS_DATA = DOCS / "data"  # data description, dictionary, profile, selected columns
RESULTS = DOCS / "results"  # reports and figures written by scripts
REVIEWS = DOCS / "reviews"  # weekly self-review sheets
NOTEBOOKS = ROOT / "notebooks"
SCRIPTS = ROOT / "scripts"
TESTS = ROOT / "tests"


def raw_csv(name: str) -> Path:
    """Raw Kaggle CSV, e.g. raw_csv("train_numeric") -> data/train_numeric.csv/train_numeric.csv."""
    return DATA / f"{name}.csv" / f"{name}.csv"

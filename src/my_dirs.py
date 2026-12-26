"""Project directories. Import from here instead of hard-coding paths.

The environment variable ``BOSCH_DATA`` points every command to another data folder. It is used for
the made-up data of ``src/synthetic.py``, so tests and CI never touch the real data.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

OTHER_DATA = os.environ.get("BOSCH_DATA")
DATA = Path(OTHER_DATA).resolve() if OTHER_DATA else ROOT / "data"
PARQUET = DATA / "parquet"
DOCS = ROOT / "docs"
MODELS = (DATA if OTHER_DATA else ROOT) / "models"  # trained models, git-ignored
RUNS = (DATA if OTHER_DATA else ROOT) / "mlruns.db"  # list of training runs (MLflow), git-ignored
DOCS_DATA = DOCS / "data"  # data description, dictionary, profile, selected columns
RESULTS = DOCS / "results"  # reports and figures written by scripts
# checksums of the data files; those of the real data are in git
DATA_MANIFEST = (DATA if OTHER_DATA else DOCS_DATA) / "data_manifest.json"
REVIEWS = DOCS / "reviews"  # weekly self-review sheets
NOTEBOOKS = ROOT / "notebooks"
SCRIPTS = ROOT / "scripts"
TESTS = ROOT / "tests"


def raw_csv(name: str) -> Path:
    """Raw Kaggle CSV, e.g. raw_csv("train_numeric") -> data/train_numeric.csv/train_numeric.csv."""
    return DATA / f"{name}.csv" / f"{name}.csv"

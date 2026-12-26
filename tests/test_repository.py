"""The repository is public: no data, model or token may ever be committed."""

import re
import subprocess

from src.my_dirs import ROOT

FORBIDDEN = re.compile(
    r"\.(parquet|npy|ubj|pkl|joblib|db|zip|env)$|^(data|models|mlruns|\.kaggle)/|(^|/)\.env"
)
MAX_BYTES = 1_000_000


def test_no_data_model_or_token_is_tracked():
    done = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    files = done.stdout.splitlines()
    assert len(files) > 100
    assert [f for f in files if FORBIDDEN.search(f)] == []
    csv = [f for f in files if f.endswith(".csv") and not f.startswith("docs/")]
    assert csv == []
    large = [f for f in files if (ROOT / f).exists() and (ROOT / f).stat().st_size > MAX_BYTES]
    assert large == []

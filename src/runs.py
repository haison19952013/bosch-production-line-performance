"""Open the list of all training and fold runs in the browser, to compare them side by side.

Usage:
    uv run python src/runs.py      # http://127.0.0.1:5000, stop with Ctrl+C

src/train.py and scripts/experiments/fold_run.py add a run each time. The page is MLflow's, reads
``mlruns.db`` and can be opened on this computer only.
"""

import argparse
import os
import subprocess
import sys

from src.model.tracking import PRIVATE, address
from src.my_dirs import RUNS


def main() -> None:
    ap = argparse.ArgumentParser(prog="python src/runs.py", description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()
    if not RUNS.is_file():
        sys.exit("error: no runs yet; src/train.py adds one")
    command = [sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", address()]
    command += ["--host", "127.0.0.1", "--port", str(args.port)]
    print(f"open http://127.0.0.1:{args.port} (Ctrl+C stops it)", flush=True)
    try:
        sys.exit(subprocess.run(command, env={**os.environ, **PRIVATE}).returncode)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

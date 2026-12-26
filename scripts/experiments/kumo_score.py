# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "structured-data-models==0.4.0",
#     "torch==2.14.1",
#     "pandas>=3.1.2",
#     "pyarrow>=26.0.1",
# ]
#
# [[tool.uv.index]]  # PyTorch for the graphics card; the one on PyPI for Windows has no CUDA
# name = "pytorch-cu130"
# url = "https://download.pytorch.org/whl/cu130"
# explicit = true
#
# [tool.uv.sources]
# torch = { index = "pytorch-cu130" }
# ///
"""Week 7.4, step 2: score the rolling folds with NVIDIA Kumo Tabular.

Runs in its own environment (the block above), so PyTorch and the NVIDIA library never become part
of the project. It reads the tables of kumo_prepare.py, does not import ``src`` and never opens the
labels of the evaluation parts.

Usage:
    uv run --script scripts/experiments/kumo_score.py check --size small --context 1000 --query 1000
    uv run --script scripts/experiments/kumo_score.py check --size large
    uv run --script scripts/experiments/kumo_score.py run --size large --draws 8
    uv run --script scripts/experiments/kumo_score.py stations
    uv run --script scripts/experiments/kumo_score.py online --size large
    uv run --script scripts/experiments/kumo_score.py kaggle --size large --draws 8

``check`` and ``online`` (start-up, memory and waiting time for a few parts) use training parts of
fold 1 only. ``run`` saves each draw, so a stopped run continues. The probabilities are those of the
context, not yet corrected for its extra failures.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"  # read when the libraries are imported
os.environ["DO_NOT_TRACK"] = "1"

import numpy as np
import pandas as pd
import sdm
import sdm.processing as sp
import torch

PARQUET = Path(__file__).resolve().parents[2] / "data" / "parquet"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHUNK = 1_000  # questions per call


def load(folder: Path, questions: str | None) -> tuple[sdm.TableTensor, dict, int]:
    """Pool and questions of a fold as one table, so that codes get the same number in both."""
    info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
    pool = pd.read_parquet(folder / "pool.parquet")
    n = len(pool)
    if questions:
        pool = pd.concat([pool, pd.read_parquet(folder / questions)], ignore_index=True)
    pool["Response"] = pool.Response.fillna(0).astype("int64")  # questions: never read again
    codes = set(info["categorical"])
    for c in info["columns"]:
        pool[c] = pool[c].astype("object" if c in codes else "float32")
    kinds = {c: "categorical" if c in codes else "numerical" for c in info["columns"]}
    table = sdm.TableTensor.from_pandas(pool, {**kinds, "Response": "categorical"}, device="cpu")
    return table, info, n


def recipe_for(model, draw: int):
    """NVIDIA's preparation, with its three ways to scale numbers taking turns over the draws.

    It rotates them over the members of one ensemble; a single member would always get the first.
    """
    recipe = model.default_recipe()
    found = [m for m in recipe.features.modules() if isinstance(m, sp.Choice)]
    assert found, "the recipe has changed: no Choice in it"
    for choice in found:
        options = list(choice.options)
        k = draw % len(options)
        choice.options = torch.nn.ModuleList(options[k:] + options[:k])
    return recipe


def score(
    model, table, context: np.ndarray, query: np.ndarray, draw: int
) -> tuple[np.ndarray, dict]:
    """Failure probability of the ``query`` rows given the ``context`` rows, and what it took."""

    def rows(i: np.ndarray):
        return table[torch.from_numpy(np.asarray(i, dtype="int64"))].to(DEVICE)

    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
        known = rows(context)
        model.fit(
            known.drop_columns("Response"),
            known[:, "Response"],
            recipe=recipe_for(model, draw),
            num_estimators=1,
            generator=torch.Generator(DEVICE).manual_seed(draw),
        )
        del known
        fitted = time.time()
        p = [
            model.predict(rows(query[i : i + CHUNK]).drop_columns("Response"))["1"]
            .numerical.float().cpu().numpy().ravel()
            for i in range(0, len(query), CHUNK)
        ]  # fmt: skip
    done = time.time()
    model.clear()
    p = np.concatenate(p)
    if len(p) != len(query) or not np.isfinite(p).all():
        raise ValueError("wrong number of probabilities, or some are not finite")
    peak = torch.cuda.max_memory_allocated() / 2**30 if DEVICE == "cuda" else float("nan")
    return p, {
        "fit_seconds": fitted - start,
        "seconds_per_1000": (done - fitted) / len(query) * 1000,
        "peak_gib": peak,
    }


def average_precision(y: np.ndarray, p: np.ndarray) -> float:
    y = y[np.argsort(-p, kind="stable")]
    return float((np.cumsum(y) / np.arange(1, len(y) + 1))[y == 1].mean())


def check(args: argparse.Namespace, data: Path) -> None:
    table, info, n = load(data / "fold_1", None)
    sets = np.load(data / "fold_1" / "check.npz")
    y = pd.read_parquet(data / "fold_1" / "pool.parquet", columns=["Response"]).Response.to_numpy()
    context, query = sets["context"], sets["query"][: args.query]
    if args.context < len(context):  # keep 10% failures in a small context
        bad, good = context[y[context] == 1], context[y[context] == 0]
        k = args.context // 10
        context = np.concatenate([bad[:k], good[: args.context - k]])
    model = sdm.models.KumoTabular(task="classification", size=args.size, device=DEVICE)
    print(f"{DEVICE}, {args.size}, context {len(context):,}, questions {len(query):,}")
    for draw in range(args.draws):
        p, cost = score(model, table, context, query, draw)
        text = ", ".join(f"{k} {v:.2f}" for k, v in cost.items())
        print(
            f"draw {draw}: PR-AUC {average_precision(y[query], p):.3f}, mean {p.mean():.3f}, {text}"
        )
    print(f"failures: questions {y[query].mean():.3f}, context {y[context].mean():.3f}")
    alone = np.concatenate([score(model, table, context, query[[i]], draw)[0] for i in range(3)])
    print(f"alone against together: largest difference {np.abs(alone - p[:3]).max():.1e}")


def score_draws(args: argparse.Namespace, model, folder: Path) -> None:
    """All questions of ``folder``, one file per draw; a draw that has its file is skipped."""
    files = [folder / f"kumo_{args.size}_draw_{d}.npz" for d in range(args.draws)]
    if all(f.exists() for f in files):
        return
    table, info, n = load(folder, "query.parquet")
    draws = np.load(folder / "draws.npy")
    for d, file in enumerate(files):
        if file.exists():
            continue
        p, cost = score(model, table, draws[d], np.arange(n, n + info["evaluation_parts"]), d)
        part = file.with_suffix(".part.npz")
        np.savez(part, p=p, **cost)
        part.replace(file)
        print(f"{folder.name}, draw {d}: {cost}", flush=True)


def run(args: argparse.Namespace, data: Path) -> None:
    model = sdm.models.KumoTabular(task="classification", size=args.size, device=DEVICE)
    for fold in range(1, 5):
        score_draws(args, model, data / f"fold_{fold}")


def kaggle(args: argparse.Namespace, data: Path) -> None:
    """The unlabelled Kaggle test parts, prepared by kumo_submission.py."""
    model = sdm.models.KumoTabular(task="classification", size=args.size, device=DEVICE)
    score_draws(args, model, data / "kaggle")


def stations(args: argparse.Namespace, data: Path) -> None:
    """The shuffled parts of kumo_stations.py, with the context of draw 0."""
    model = sdm.models.KumoTabular(task="classification", size=args.size, device=DEVICE)
    for fold in range(1, 5):
        folder = data / f"fold_{fold}"
        table, _, n = load(folder, "stations_query.parquet")
        context = np.load(folder / "draws.npy")[0]
        p, cost = score(model, table, context, np.arange(n, len(table)), 0)
        np.savez(folder / "stations_kumo.npz", p=p)
        print(f"fold {fold}: {len(p):,} rows, {cost}", flush=True)


def online(args: argparse.Namespace, data: Path) -> None:
    """What a service would need: start-up, memory for one fitted context, waiting time per call.

    The question rows are already on the processor as a table; reading a request is not included.
    """
    assert DEVICE == "cuda", "measured on the graphics card only"
    start = time.time()
    subprocess.run([sys.executable, "-c", "import sdm"], check=True)
    libraries = time.time() - start
    table, _, _ = load(data / "fold_1", None)
    sets = np.load(data / "fold_1" / "check.npz")
    context, query = sets["context"], sets["query"]

    def rows(i: np.ndarray):
        return table[torch.from_numpy(np.asarray(i, dtype="int64"))].to(DEVICE)

    def held() -> float:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        return torch.cuda.memory_allocated() / 2**30

    out: dict = {"size": args.size, "columns": table.shape[1] - 1, "context": len(context)}
    out["libraries_seconds"] = libraries
    with torch.autocast(DEVICE, dtype=torch.float16):
        start = time.time()
        model = sdm.models.KumoTabular(task="classification", size=args.size, device=DEVICE)
        out["weights_gib"] = held()
        out["weights_seconds"] = time.time() - start
        start, known = time.time(), rows(context)
        model.fit(
            known.drop_columns("Response"),
            known[:, "Response"],
            recipe=recipe_for(model, 0),
            num_estimators=1,
            generator=torch.Generator(DEVICE).manual_seed(0),
        )
        del known
        out["fitted_gib"] = held()
        out["fit_seconds"] = time.time() - start
        for size in (1, 100, 1_000):
            took = []
            for i in range(21):
                q = query[(i * size) % (len(query) - size) :][:size]
                start = time.time()
                model.predict(rows(q).drop_columns("Response"))["1"].numerical.float().cpu()
                took.append(time.time() - start)
            out[f"predict_{size}"] = {
                "first": took[0],
                "median": float(np.median(took[1:])),
                "slowest": max(took[1:]),
            }
    out["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    text = json.dumps(out, indent=2)
    (data / f"online_{args.size}.json").write_text(text, encoding="utf-8")
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["check", "run", "stations", "online", "kaggle"])
    ap.add_argument("--size", choices=["small", "medium", "large"], default="large")
    ap.add_argument("--draws", type=int, default=1)
    ap.add_argument("--columns", type=int, default=100, help="as in kumo_prepare.py")
    ap.add_argument("--context", type=int, default=60_000, help="only for check")
    ap.add_argument("--query", type=int, default=4_096, help="only for check")
    args = ap.parse_args()
    data = PARQUET / ("kumo" if args.columns == 100 else f"kumo_{args.columns}")
    modes = {"check": check, "run": run, "stations": stations, "online": online, "kaggle": kaggle}
    modes[args.what](args, data)


if __name__ == "__main__":
    main()

"""Week 7.7, step 2b: does it help to know how far a measurement is from its recent normal value?

For every raw column of the XGBoost model and every part: the value minus the median of the last
1,000 (or 10,000) values of that column, over parts whose last measurement came before that of the
part. No results are used, so nothing has to wait for them. Versions:

  add 1,000, add 10,000           the XGBoost model plus the 702 differences
  instead 1,000, instead 10,000   the differences in place of the 702 raw columns

Rule, written before the run (docs/plan.md, 7.7):

- Every version and the XGBoost model are fitted on the training parts of a fold without their last
  15%, and scored on these 15% (passes weighted up to their real number). The version with the
  highest mean PR-AUC over the four folds is chosen. If the XGBoost model is the highest, the test
  ends there and the evaluation blocks are not used.
- The chosen version is fitted on all training parts of each fold and scored on the four blocks. It
  replaces the XGBoost model if: the 95% paired interval of pooled PR-AUC is above 0, it is not
  worse in at least 3 of 4 blocks, and recall at 3% alerts does not fall.

Settings of the XGBoost model, three seeds. Train and valid parts only; the test split is never
read. The differences are kept in data/parquet/recent/. Writes docs/results/recent_normal.md.

Usage: uv run python scripts/experiments/recent_normal.py differences   (once)
       uv run python scripts/experiments/recent_normal.py choose
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

from src.features.tables import kept_columns
from src.model.working_model import fit
from src.my_dirs import PARQUET, RESULTS
from src.research.fold_data import load_fold, matrices
from src.research.fold_models import WORKERS
from src.research.recent import recent_median
from src.research.reporting import md_table
from src.research.version_test import blocks_report, choose, inner_data
from src.splits import assert_no_test, load_timeline, pool_positions

FOLDER = PARQUET / "recent"
WINDOWS = (1_000, 10_000)
VERSIONS = {f"{how} {w:,}": (how, w) for how in ("add", "instead") for w in WINDOWS}
JOBS = 8


def in_scope() -> pd.DataFrame:
    """Train and valid parts in the order of the saved differences."""
    tl = load_timeline()
    rows = pool_positions(tl)
    assert_no_test(tl.split.to_numpy()[rows])
    return tl.iloc[rows].reset_index(drop=True)


def differences_of(columns: list[str]) -> pd.DataFrame:
    """Fill the saved differences of ``columns``; returns how much their normal value moves."""
    parts, kept = in_scope(), kept_columns()
    x = pd.read_parquet(PARQUET / "train_numeric.parquet", columns=["Id", *columns])
    x = x.set_index("Id").loc[parts.Id]
    done, rows = parts.t_max.to_numpy(), []
    for w in WINDOWS:
        out = np.load(FOLDER / f"diff_{w}.npy", mmap_mode="r+")
        for c in columns:
            v = x[c].to_numpy(dtype="float64")
            normal = recent_median(v, done, w)
            out[:, kept.index(c)] = v - normal
            rows.append({"column": c, "window": w, "moves": np.nanstd(normal) / np.nanstd(v)})
        out.flush()
    return pd.DataFrame(rows)


def differences() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    parts, kept = in_scope(), kept_columns()
    for w in WINDOWS:
        shape = (len(parts), len(kept))
        np.lib.format.open_memmap(FOLDER / f"diff_{w}.npy", "w+", "float32", shape).flush()
    parts[["Id"]].to_parquet(FOLDER / "ids.parquet", index=False)
    with ProcessPoolExecutor(JOBS) as pool:
        moves = pd.concat(pool.map(differences_of, [kept[i :: JOBS * 2] for i in range(JOBS * 2)]))
    moves.to_parquet(FOLDER / "moves.parquet", index=False)
    print(moves.groupby("window").moves.describe().round(3).to_string())


def with_differences(x: pd.DataFrame, ids: np.ndarray, version: str) -> pd.DataFrame:
    """The columns of a version for the parts ``ids``, given the columns of the model for them."""
    how, w = VERSIONS[version]
    kept = kept_columns()
    rows = pd.Index(pd.read_parquet(FOLDER / "ids.parquet").Id).get_indexer(ids)
    if (rows < 0).any():
        raise ValueError("no saved differences for some parts")
    d = np.asarray(np.load(FOLDER / f"diff_{w}.npy", mmap_mode="r")[rows])
    d = pd.DataFrame(d, columns=[f"diff_{c}" for c in kept], index=x.index)
    return pd.concat([x if how == "add" else x.drop(columns=kept), d], axis=1)


def inner_scores(k: int) -> dict[str, float]:
    """PR-AUC of the model and every version on the last 15% of the training parts of fold ``k``."""
    d = inner_data(k)
    out = {"XGBoost model": d.score(d.x)}
    out |= {n: d.score(with_differences(d.x, d.ids, n)) for n in VERSIONS}
    print(f"fold {k + 1}: {out}", flush=True)
    return out


def block_scores(k: int, version: str) -> pd.DataFrame:
    """Id, fold, label and probability of ``version`` for the parts of evaluation block ``k``."""
    d = load_fold(k)
    a, b = matrices(d)
    ids = np.sort(d.ids_eval)
    a, b = with_differences(a, d.ids_train, version), with_differences(b, ids, version)
    p = fit(a, d.y_train).predict(b)
    return pd.DataFrame({"Id": ids, "fold": k + 1, "Response": d.y_eval, "p": p})


def compare() -> None:
    with ProcessPoolExecutor(WORKERS) as pool:
        inner, best = choose(list(pool.map(inner_scores, range(4))))
    moves = pd.read_parquet(FOLDER / "moves.parquet").groupby("window").moves
    move = ", ".join(f"{q:.0%} ({w:,} parts)" for w, q in moves.median().items())
    text = [
        "# Does the distance to the recent normal value help? (week 7.7, step 2b)",
        "",
        "Generated by `scripts/experiments/recent_normal.py`; its docstring holds the versions "
        "and the rule, written before the run. Test split not read.",
        "",
        "How much does the normal value move? Spread over time of the recent median, as a share of "
        f"the spread of the measurement itself, median over the columns: {move}.",
        "",
        "## Choosing, on the last 15% of each fold's training parts",
        "",
        md_table(inner),
        "",
    ]
    if best == "XGBoost model":
        text += [
            "**No version beats the XGBoost model here, so the evaluation blocks were not "
            "used. The XGBoost model stays.**"
        ]
    else:
        with ProcessPoolExecutor(WORKERS) as pool:
            df = pd.concat(pool.map(partial(block_scores, version=best), range(4)))
        text += blocks_report(df.reset_index(drop=True), best)
    (RESULTS / "recent_normal.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text[8:]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["differences", "choose"])
    {"differences": differences, "choose": compare}[ap.parse_args().what]()


if __name__ == "__main__":
    main()

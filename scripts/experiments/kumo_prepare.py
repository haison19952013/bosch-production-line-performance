"""Week 7.4, step 1: the tables that NVIDIA Kumo Tabular gets, and XGBoost on the same columns.

Per rolling fold, from its training parts only (docs/foundation_model_plan.md, section 4):

1. pool      every failure and 30% of the passes; route flag, counts, categorical columns and every
             numeric column that is filled in at least 1% of the passes and not constant
2. columns   the 100 with the highest total gain in XGBoost with the settings of S
3. contexts  8 draws of 60,000 parts: all failures plus random passes
4. XGB-100   S on those 100 columns, and once more on the parts of the first draw only

Fold 1 also gets a check set for trying the model before the real run. It is made of training parts
only: the later 15% are the questions, the context comes from the parts before.

Test split never read. Nothing here has a label of an evaluation part except scores.parquet, which
the scoring script does not open. Writes data/parquet/kumo/fold_<k>/.

Usage: uv run python scripts/experiments/kumo_prepare.py   (about 2 minutes)
With ``--columns 500`` the tables of the extra run with more columns go to data/parquet/kumo_500/.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.tables import (
    category_value_counts,
    counts_with_flag,
    fit_category_codes,
    keep_part_sql,
    load_category_codes,
    load_features,
    load_ids,
    raw_numeric_columns,
)
from src.model.working_model import POOL_PCT, WorkingModel, category_candidates, fit
from src.my_dirs import PARQUET
from src.research.context import draw_context, filled_columns, rank_columns
from src.research.fold_models import WORKERS
from src.splits import assert_no_test, inner_time_split, load_timeline, rolling_folds

SIZE, DRAWS = 60_000, 8
CHECK_FAILURES, CHECK_PARTS = 100, 4_096


def check_set(tl: pd.DataFrame, ids: np.ndarray, y: np.ndarray, delay: float) -> dict:
    """Context and question rows of the pool, all from the training parts of the fold."""
    when = tl.set_index("Id").loc[ids]
    early, late = inner_time_split(when.t_min.to_numpy(), when.t_max.to_numpy(), delay)
    rng = np.random.default_rng(0)
    failures = rng.choice(late[y[late] == 1], CHECK_FAILURES, replace=False)
    passes = rng.choice(late[y[late] == 0], CHECK_PARTS - CHECK_FAILURES, replace=False)
    first = rng.permutation(np.concatenate([failures, passes[: 1_000 - CHECK_FAILURES]]))
    rows, share = draw_context(y[early], SIZE, seed=0)
    return {
        "context": early[rows],
        "query": np.concatenate([first, passes[1_000 - CHECK_FAILURES :]]),
        "pass_share": share * POOL_PCT / 100,
    }


def prepare(k: int, columns: int) -> str:
    tl = load_timeline()
    fold = rolling_folds(tl)[k]
    ids, split = tl.Id.to_numpy(), tl.split.to_numpy()
    for rows in (fold.train, fold.evaluate):
        assert_no_test(split[rows])
    train_ids, eval_ids = ids[fold.train], ids[fold.evaluate]
    out: Path = PARQUET / ("kumo" if columns == 100 else f"kumo_{columns}") / f"fold_{k + 1}"
    out.mkdir(parents=True, exist_ok=True)

    cnt, keep = counts_with_flag(), keep_part_sql(POOL_PCT, "n")
    x, y, _ = load_features(keep, raw_numeric_columns(), cnt, train_ids)
    pool_ids = load_ids(keep, train_ids)
    levels = fit_category_codes(category_value_counts(train_ids, columns=category_candidates(tl)))
    x = x[filled_columns(x, y)]
    x = pd.concat([x, load_category_codes(pool_ids, levels)], axis=1)
    offered = x.shape[1]
    top = rank_columns(fit(x, y), columns)
    x = x[top].copy()
    model = fit(x, y)

    draws = [draw_context(y, SIZE, seed) for seed in range(DRAWS)]
    share = draws[0][1] * POOL_PCT / 100
    rows = draws[0][0]
    small = WorkingModel(fit(x.iloc[rows].reset_index(drop=True), y[rows]).models, share)
    if k == 0:
        np.savez(out / "check.npz", **check_set(tl, pool_ids, y, fold.delay))

    raw = [c for c in top if c in set(raw_numeric_columns())]
    q, y_eval, _ = load_features("true", raw, cnt, eval_ids)
    q = pd.concat([q, load_category_codes(eval_ids, levels)], axis=1)[top]
    scores = {
        f"xgb_{columns}": model.predict(q),
        f"xgb_{columns}_draw_0": small.predict(q),
    }
    pd.DataFrame({"Id": np.sort(eval_ids), "Response": y_eval, **scores}).to_parquet(
        out / "scores.parquet", index=False
    )
    x.assign(Response=y).to_parquet(out / "pool.parquet", index=False)
    q.to_parquet(out / "query.parquet", index=False)
    np.save(out / "draws.npy", np.stack([r for r, _ in draws]))
    info = {
        "fold": k + 1,
        "columns_offered": offered,
        "columns": top,
        "categorical": [c for c in top if c.startswith("cat_")],
        "pass_share": share,
        "pool_parts": len(y),
        "failures": int(y.sum()),
        "failure_share_of_context": float(y.sum() / SIZE),
        "evaluation_parts": len(y_eval),
    }
    (out / "info.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    kinds = pd.Series(top).str.extract(r"^(cat_|cnt_|route)")[0].fillna("numeric").value_counts()
    return (
        f"fold {k + 1}: {offered} columns offered, {len(top)} kept ({kinds.to_dict()}), pool "
        f"{len(y):,}, failures {y.sum():,}, pass share {share:.1%}, evaluation {len(y_eval):,}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--columns", type=int, default=100)
    args = ap.parse_args()
    with ProcessPoolExecutor(WORKERS) as workers:
        for line in workers.map(partial(prepare, columns=args.columns), range(4)):
            print(line, flush=True)


if __name__ == "__main__":
    main()

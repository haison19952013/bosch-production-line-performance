"""Week 7.7, step 1: how many columns does the XGBoost model need?

Per rolling fold, from its training parts only:

1. The pool of the fold (every failure, 30% of the passes) is cut in time: the last 15% are for
   choosing, the parts before them for fitting (``inner_time_split``, with the label delay).
2. XGBoost with the settings of the XGBoost model is fitted on all columns of the early part. Its
   total gain ranks the columns, and it is fitted again on the best 25, 50, 100, 200 and 400.
3. Each version scores the last 15%; passes are weighted up to their real number.

Rule, written before the run (docs/plan.md, 7.7):

- Number of columns: the smallest one whose mean inner PR-AUC over the four folds is within one
  standard error of the best (paired bootstrap of the parts, 200 resamples).
- That one version is ranked and fitted again on all training parts of each fold and scored on the
  four evaluation blocks. It replaces the XGBoost model if, against the XGBoost model: the 95%
  paired interval of pooled PR-AUC does not reach below -0.003, it is not worse in at least 3 of 4
  blocks, and recall at 3% alerts does not fall. Being as good is enough, because the model gets
  simpler.

Known before the run: on these blocks 100 columns gave +0.0032 (4 of 4 blocks) and about 430 columns
+0.0012 (week 7.4). So the blocks confirm rather than discover; the choice comes from the inner
parts. Test split never read. Writes docs/results/fewer_columns.md.

Usage: uv run python scripts/experiments/fewer_columns.py   (about 6 minutes)
"""

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.features.tables import (
    counts_with_flag,
    load_category_codes,
    load_features,
    raw_numeric_columns,
)
from src.model.working_model import POOL_PCT, fit
from src.my_dirs import PARQUET, RESULTS
from src.research.comparison import Comparison, same_parts
from src.research.context import filled_columns, pool_table, rank_columns
from src.research.fold_models import SCORES, WORKERS
from src.research.reporting import md_table
from src.splits import assert_no_test, inner_time_split, load_timeline, rolling_folds

SIZES = (25, 50, 100, 200, 400)
ALL = "all"
RESAMPLES = 200
MARGIN = -0.003


def fold_parts(k: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, float]:
    """Timeline of all parts, Ids to fit on, Ids of the block, and the label delay of fold ``k``."""
    tl = load_timeline()
    fold = rolling_folds(tl)[k]
    ids, split = tl.Id.to_numpy(), tl.split.to_numpy()
    for rows in (fold.train, fold.evaluate):
        assert_no_test(split[rows])
    return tl, ids[fold.train], ids[fold.evaluate], fold.delay


def inner_scores(k: int) -> dict:
    """PR-AUC of every version on the last 15% of the training parts, and on resamples of them."""
    tl, train_ids, _, delay = fold_parts(k)
    x, y, ids, _, _ = pool_table(tl, train_ids, None)
    when = tl.set_index("Id").loc[ids]
    early, late = inner_time_split(when.t_min.to_numpy(), when.t_max.to_numpy(), delay)
    codes = [c for c in x.columns if c.startswith("cat_")]
    # the later parts must not choose columns
    columns = [*filled_columns(x.iloc[early].drop(columns=codes), y[early]), *codes]
    a, b = x.iloc[early][columns].reset_index(drop=True), x.iloc[late][columns]
    full = fit(a, y[early])
    order = rank_columns(full, len(columns))
    p = {n: fit(a[order[:n]], y[early]).predict(b[order[:n]]) for n in SIZES}
    p[ALL] = full.predict(b)

    y_late, weight = y[late], np.where(y[late] == 1, 1.0, 100 / POOL_PCT)
    rng = np.random.default_rng(k)
    draws = [rng.integers(0, len(late), len(late)) for _ in range(RESAMPLES)]

    def ap(v: np.ndarray, i=slice(None)) -> float:
        return average_precision_score(y_late[i], v[i], sample_weight=weight[i])

    return {
        "failures": int(y_late.sum()),
        "offered": len(columns),
        "used": len(order),
        "ap": {n: ap(v) for n, v in p.items()},
        "boot": {n: np.array([ap(v, i) for i in draws]) for n, v in p.items()},
    }


def block_scores(k: int, n: int) -> tuple[pd.DataFrame, list[str]]:
    """Probabilities for evaluation block ``k`` with the ``n`` best columns of the fold."""
    tl, train_ids, eval_ids, _ = fold_parts(k)
    x, y, _, levels, _ = pool_table(tl, train_ids, n)
    top = list(x.columns)
    model = fit(x, y)
    raw = set(raw_numeric_columns())
    q, y_eval, _ = load_features("true", [c for c in top if c in raw], counts_with_flag(), eval_ids)
    q = pd.concat([q, load_category_codes(eval_ids, levels)], axis=1)[top]
    out = {"Id": np.sort(eval_ids), "fold": k + 1, "Response": y_eval, "p": model.predict(q)}
    return pd.DataFrame(out), top


def choose(folds: list[dict]) -> tuple[pd.DataFrame, int | str]:
    """The table of the inner scores and the chosen number of columns."""
    names = [*SIZES, ALL]
    each = {n: [f["ap"][n] for f in folds] for n in names}
    boot = {n: np.mean([f["boot"][n] for f in folds], axis=0) for n in names}
    mean = {n: float(np.mean(v)) for n, v in each.items()}
    best = max(names, key=mean.get)
    error = {n: float(np.std(boot[best] - boot[n], ddof=1)) for n in names}
    chosen = next(n for n in names if mean[best] - mean[n] <= error[n])
    rows = [
        {
            "columns": n,
            **{f"fold {i + 1}": f"{v:.4f}" for i, v in enumerate(each[n])},
            "mean PR-AUC": f"{mean[n]:.4f}",
            "gap to the best (1 SE)": f"{mean[best] - mean[n]:.4f} ({error[n]:.4f})",
            "": "**chosen**" if n == chosen else "best" if n == best else "",
        }
        for n in names
    ]
    return pd.DataFrame(rows), chosen


def main() -> None:
    with ProcessPoolExecutor(WORKERS) as pool:
        folds = list(pool.map(inner_scores, range(4)))
    inner, chosen = choose(folds)
    print(inner.to_string(), flush=True)
    text = [
        "# How many columns does the XGBoost model need? (week 7.7, step 1)",
        "",
        "Generated by `scripts/experiments/fewer_columns.py`; its docstring holds the rule, "
        "written before the run. Settings of the XGBoost model, three seeds. Test split not read.",
        "",
        "## Choosing the number, on the last 15% of each fold's training parts",
        "",
        f"Failures in these parts: {', '.join(str(f['failures']) for f in folds)}. Columns "
        f"offered per fold: {', '.join(str(f['offered']) for f in folds)}; used by a tree: "
        f"{', '.join(str(f['used']) for f in folds)}.",
        "",
        md_table(inner),
        "",
    ]
    if chosen == ALL:
        text += ["Chosen: all columns. **The XGBoost model stays as it is.**"]
    else:
        with ProcessPoolExecutor(WORKERS) as pool:
            parts, tops = zip(*pool.map(partial(block_scores, n=chosen), range(4)), strict=True)
        df = pd.concat(parts, ignore_index=True)
        old = pd.read_parquet(PARQUET / SCORES)
        same_parts(df, old)
        new = f"{chosen} columns"
        df["s"] = old.p.to_numpy()
        t = load_timeline().set_index("Id").t_min.loc[df.Id].to_numpy()
        c = Comparison(df, {"XGBoost model, 767 columns": "s", new: "p"}, t)
        low, _ = c.parts_interval(new, "XGBoost model, 767 columns")
        blocks = c.not_worse(new, "XGBoost model, 767 columns")
        recall = c.recall3[new] - c.recall3["XGBoost model, 767 columns"]
        ok = [low >= MARGIN, blocks >= 3, recall >= 0]
        df.drop(columns="s").to_parquet(PARQUET / "fewer_columns_scores.parquet", index=False)
        always = set(tops[0]).intersection(*tops[1:])
        checks = pd.DataFrame(
            {
                "condition": [
                    f"95% interval of the PR-AUC difference does not reach below {MARGIN}",
                    "not worse in at least 3 of 4 blocks",
                    "recall at 3% alerts does not fall",
                ],
                "found": [f"starts at {low:+.4f}", f"{blocks} of 4", f"{recall:+.4f}"],
                "met": ["yes" if v else "**no**" for v in ok],
            }
        )
        text += [
            "## The chosen version on the four evaluation blocks",
            "",
            md_table(c.table()),
            "",
            md_table(pd.DataFrame([c.gap(new, "XGBoost model, 767 columns")])),
            "",
            md_table(checks),
            "",
            f"**By the rule: {'fewer columns replace' if all(ok) else 'the XGBoost model keeps'} "
            "the 767 columns.**"
            f" {len(always)} of the {chosen} columns are chosen in all four folds.",
        ]
    (RESULTS / "fewer_columns.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text[-14:]))


if __name__ == "__main__":
    main()

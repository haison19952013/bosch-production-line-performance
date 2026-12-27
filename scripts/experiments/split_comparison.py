"""Week 6.4: the same model under four split schemes, and how much a random split inflates it.

Pool: train and valid parts (test split never read). Schemes, each scored on unsampled evaluation
parts, trained on every failure plus 10% of the passes of its training parts:
  random        4-fold random split (shuffled), parts of any period on both sides
  stratified    4-fold random split that keeps the failure share equal in every fold
  single cut    train split against valid split (the split of weeks 2 to 4)
  rolling       the four rolling time-ordered folds (`src.splits.rolling_folds`)

Models: the XGBoost model (route flag + 51 route counts + categorical columns) and the neighbour
model (XGBoost model + the Id-neighbour features with the Kaggle test parts; a dataset_conditional
benchmark, docs/data/leakage_risks.md risk 11). The categorical columns are the 13 found on the
first rolling fold's training window. XGBoost, three seeds averaged, odds-corrected. Kaggle's own
test split is interleaved in time with the training parts, so the random rows are the best guide to
what a Kaggle submission scores.

Writes docs/results/split_comparison.md.

Usage: uv run python scripts/experiments/split_comparison.py
"""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef
from sklearn.model_selection import KFold, StratifiedKFold

from src.config import COST_FN, COST_FP
from src.features.tables import category_value_counts, counts_with_flag, fit_category_codes
from src.metrics import cost_at, recall_at_rate
from src.model.calibration import theory_threshold
from src.my_dirs import PARQUET, RESULTS
from src.research.fold_data import load_fold_data
from src.research.fold_models import score_seeds
from src.research.neighbours import nb_columns
from src.research.reporting import md_table
from src.splits import Fold, assert_no_test, load_timeline, rolling_folds

MIN_COUNT = 100
SEEDS = (0, 1, 2)
NAN = float("nan")


def schemes(tl: pd.DataFrame) -> dict[str, list[Fold]]:
    pool = np.flatnonzero(
        tl.split.isin(["train", "valid"]).to_numpy() & tl.t_min.notna().to_numpy()
    )
    y = tl.Response.to_numpy()

    def make(name: str, k: int, tr: np.ndarray, te: np.ndarray) -> Fold:
        return Fold(f"{name} {k + 1}", NAN, NAN, NAN, pool[tr], pool[te])

    random = [
        make("random", k, tr, te)
        for k, (tr, te) in enumerate(KFold(4, shuffle=True, random_state=0).split(pool))
    ]
    strat = [
        make("stratified", k, tr, te)
        for k, (tr, te) in enumerate(
            StratifiedKFold(4, shuffle=True, random_state=0).split(pool, y[pool])
        )
    ]
    split = tl.split.to_numpy()
    ok = tl.t_min.notna().to_numpy()
    cut = Fold(
        "single cut",
        NAN,
        NAN,
        NAN,
        np.flatnonzero((split == "train") & ok),
        np.flatnonzero((split == "valid") & ok),
    )
    return {
        "random": random,
        "stratified": strat,
        "single cut": [cut],
        "rolling": rolling_folds(tl),
    }


def main() -> None:
    tl = load_timeline()
    ids, labels = tl.Id.to_numpy(), tl.split.to_numpy()
    cnt = counts_with_flag()
    nb = pd.read_parquet(PARQUET / "neighbour_features.parquet").set_index("Id")
    nb_cols = nb_columns("full")
    sch = schemes(tl)
    first = sch["rolling"][0]
    candidates = list(fit_category_codes(category_value_counts(ids[first.train]), MIN_COUNT))
    thr = theory_threshold(COST_FP, COST_FN)

    res = {s: {"XGBoost model": [], "neighbour model": []} for s in sch}
    ys = {s: [] for s in sch}
    for s, folds in sch.items():
        for f in folds:
            assert_no_test(labels[f.train])
            assert_no_test(labels[f.evaluate])
            t0 = time.time()
            d = load_fold_data(f, ids, [], cnt, candidates, MIN_COUNT)
            parts = [d.x_train[["route_flag"]], d.x_train.filter(like="cnt_"), d.cat_train]
            parts_e = [d.x_eval[["route_flag"]], d.x_eval.filter(like="cnt_"), d.cat_eval]
            a, b = pd.concat(parts, axis=1), pd.concat(parts_e, axis=1)
            res[s]["XGBoost model"].append(
                score_seeds(a, d.y_train, b, d.scale_pos_weight, seeds=SEEDS)
            )
            an = pd.concat([a, nb.loc[d.ids_train, nb_cols].reset_index(drop=True)], axis=1)
            bn = pd.concat([b, nb.loc[d.ids_eval, nb_cols].reset_index(drop=True)], axis=1)
            res[s]["neighbour model"].append(
                score_seeds(an, d.y_train, bn, d.scale_pos_weight, seeds=SEEDS)
            )
            ys[s].append(d.y_eval)
            print(f"{f.name} done ({time.time() - t0:.0f}s)", flush=True)
            del d

    rows, lift = [], {}
    for s in sch:
        y = np.concatenate(ys[s])
        prev = y.mean()
        for m in ("XGBoost model", "neighbour model"):
            p = np.concatenate(res[s][m])
            per = [average_precision_score(yk, pk) for yk, pk in zip(ys[s], res[s][m], strict=True)]
            ap = average_precision_score(y, p)
            cost = cost_at(y, p, thr, COST_FP, COST_FN) / (y.sum() * COST_FN)
            lift[(s, m)] = ap / prev
            rows.append(
                {
                    "scheme": s,
                    "model": m,
                    "evaluation parts": f"{len(y):,}",
                    "failures": int(y.sum()),
                    "prevalence": f"{prev:.3%}",
                    "PR-AUC": f"{ap:.4f}",
                    "lift (PR-AUC / prevalence)": f"{ap / prev:.1f}",
                    "fold range (PR-AUC)": f"{min(per):.4f} to {max(per):.4f}",
                    "recall@1%": f"{recall_at_rate(y, p, 0.01):.3f}",
                    "recall@3%": f"{recall_at_rate(y, p, 0.03):.3f}",
                    f"MCC at p >= {thr:.2%}": f"{matthews_corrcoef(y, p >= thr):.3f}",
                    "cost vs nothing": f"{cost:.1%}",
                }
            )
    infl = []
    for s in ("random", "stratified", "single cut"):
        for m in ("XGBoost model", "neighbour model"):
            infl.append(
                {
                    "scheme": s,
                    "model": m,
                    "lift against rolling": f"{lift[(s, m)] / lift[('rolling', m)]:.2f}x",
                }
            )

    text = [
        "# Split comparison: the same model under four split schemes",
        "",
        "Generated by `scripts/experiments/split_comparison.py`. Pool: train and valid parts (test "
        "not read). Training: every failure plus 10% of the passes of the training parts; "
        "evaluation: all evaluation parts, unsampled. XGBoost, three seeds averaged, "
        "odds-corrected before pooling. **The XGBoost model** = route flag, 51 route counts, 13 "
        "categorical "
        "columns (part-only). **The neighbour model** = the XGBoost model plus the Id-neighbour "
        "features with the Kaggle test parts "
        "(`dataset_conditional`, leakage risk 11).",
        "",
        md_table(pd.DataFrame(rows)),
        "",
        "Prevalence differs by scheme (random folds see the pooled period, the single cut sees "
        "only valid), and PR-AUC grows with prevalence, so compare the lift column and the "
        "recall columns, not raw PR-AUC across schemes. MCC and cost use the theory rule "
        f"p >= {thr:.2%} without tuning.",
        "",
        "## Inflation against the rolling estimate (ratio of lifts)",
        "",
        md_table(pd.DataFrame(infl)),
        "",
        "A ratio above 1 means the scheme reports a better model than the time-ordered folds do. "
        "Kaggle's test parts are interleaved in time with the training parts, so the random "
        "rows are the best guide to a Kaggle score; the rolling rows are the better guide to "
        "performance on later production.",
    ]
    (RESULTS / "split_comparison.md").write_text("\n".join(text), encoding="utf-8")


if __name__ == "__main__":
    main()

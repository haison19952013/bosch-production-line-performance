"""Week 6.3: the Id-neighbour benchmark (dataset_conditional, never the working model).

Question: how much does a model gain from the `Id` and start time of the parts around a part,
and is the gain an `Id` effect? Read docs/data/leakage_risks.md risk 11: close-`Id` neighbours
with the same start time are copies of the same part's record, so this is a benchmark and a
leakage case study. No selection decision rests on it.

Same rolling folds and training as `categorical_folds.py` (test never read). Configurations:
  XGBoost model                 route flag + 51 route counts + categorical columns (the working
                                model)
  XGBoost model + lab           XGBoost model + neighbour features from the labelled parts only
  XGBoost model + full          XGBoost model + neighbour features with the unlabelled Kaggle test
                                parts added
  XGBoost model + strict        XGBoost model + only `strict_gap_next` (drops neighbours with
                                timestamps after this
                    part's last one)
  XGBoost model + shuffled      control: XGBoost model + the `full` features after shuffling the Ids
                                among parts that
                    share a start time (only group size and timing remain)

Also reports, on train and valid parts, the failure rate of parts whose next neighbour has an `Id`
at most 3 higher, for each variant (no model).

Writes docs/results/neighbour_benchmark.md.

Usage: uv run python scripts/experiments/neighbour_benchmark.py
"""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef

from src.config import COST_FN, COST_FP
from src.features.tables import (
    SAMPLE_PASS_PCT,
    category_value_counts,
    counts_with_flag,
    fit_category_codes,
    kept_columns,
)
from src.metrics import cost_at, recall_at_rate
from src.model.calibration import theory_threshold
from src.my_dirs import PARQUET, RESULTS
from src.research.bootstrap import interval, paired_bootstrap
from src.research.fold_data import load_fold_data
from src.research.fold_models import score_seeds
from src.research.neighbours import nb_columns
from src.research.reporting import md_table
from src.splits import assert_no_test, load_timeline, rolling_folds

SEEDS = (0, 1, 2)
MIN_COUNT = 100
N_BOOT = 200
CONFIGS = {
    "XGBoost model": [],
    "XGBoost model + lab": nb_columns("lab"),
    "XGBoost model + full": nb_columns("full"),
    "XGBoost model + strict": ["nb_full_strict_gap_next"],
    "XGBoost model + shuffled (control)": nb_columns("shuf"),
}


def close_table(tl: pd.DataFrame, nb: pd.DataFrame) -> pd.DataFrame:
    """Failure rate of parts whose next neighbour has an Id 1 to 3 higher, per variant."""
    d = tl[tl.split.isin(["train", "valid"])][["Id", "Response", "split"]].merge(nb, on="Id")
    rows = []
    for label, col in [
        ("labelled parts only", "nb_lab_gap_next"),
        ("with Kaggle test parts", "nb_full_gap_next"),
        ("strict (with Kaggle test parts)", "nb_full_strict_gap_next"),
        ("control: Ids shuffled within start time", "nb_shuf_gap_next"),
    ]:
        close = d[col].between(1, 3)
        for split in ("train", "valid"):
            s = d.split == split
            n_f = d.Response[s].sum()
            rows.append(
                {
                    "variant": label,
                    "split": split,
                    "close parts": f"{int((close & s).sum()):,}",
                    "failure rate, close": f"{d.Response[close & s].mean():.2%}",
                    "failure rate, other": f"{d.Response[~close & s].mean():.2%}",
                    "share of failures": f"{d.Response[close & s].sum() / n_f:.1%}",
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    tl = load_timeline()
    folds = rolling_folds(tl)
    cols, cnt = kept_columns(), counts_with_flag()
    ids, labels = tl.Id.to_numpy(), tl.split.to_numpy()
    nb = pd.read_parquet(PARQUET / "neighbour_features.parquet")
    nbi = nb.set_index("Id")

    candidates = list(fit_category_codes(category_value_counts(ids[folds[0].train]), MIN_COUNT))
    thr = theory_threshold(COST_FP, COST_FN)
    ys, scores = [], {n: [] for n in CONFIGS}
    for f in folds:
        assert_no_test(labels[f.train])
        assert_no_test(labels[f.evaluate])
        t0 = time.time()
        d = load_fold_data(f, ids, cols, cnt, candidates, MIN_COUNT)
        base_t = pd.concat(
            [d.x_train[["route_flag"]], d.x_train.filter(like="cnt_"), d.cat_train], axis=1
        )
        base_e = pd.concat(
            [d.x_eval[["route_flag"]], d.x_eval.filter(like="cnt_"), d.cat_eval], axis=1
        )
        for name, extra in CONFIGS.items():
            a, b = base_t, base_e
            if extra:
                a = pd.concat([a, nbi.loc[d.ids_train, extra].reset_index(drop=True)], axis=1)
                b = pd.concat([b, nbi.loc[d.ids_eval, extra].reset_index(drop=True)], axis=1)
            scores[name].append(score_seeds(a, d.y_train, b, d.scale_pos_weight, seeds=SEEDS))
        ys.append(d.y_eval)
        print(f"{f.name} done ({time.time() - t0:.0f}s)", flush=True)
        del d

    y_all = np.concatenate(ys)
    p_all = {n: np.concatenate(v) for n, v in scores.items()}
    cost_none = int(y_all.sum()) * COST_FN
    rows = []
    for n in CONFIGS:
        flag = p_all[n] >= thr
        cost = cost_at(y_all, p_all[n], thr, COST_FP, COST_FN) / cost_none
        rows.append(
            {
                "configuration": n,
                **{
                    f"block {k + 1}": f"{average_precision_score(ys[k], scores[n][k]):.4f}"
                    for k in range(len(folds))
                },
                "pooled PR-AUC": f"{average_precision_score(y_all, p_all[n]):.4f}",
                "recall@1%": f"{recall_at_rate(y_all, p_all[n], 0.01):.3f}",
                "recall@3%": f"{recall_at_rate(y_all, p_all[n], 0.03):.3f}",
                f"MCC at p >= {thr:.2%}": f"{matthews_corrcoef(y_all, flag):.3f}",
                "cost vs flagging nothing": f"{cost:.1%}",
            }
        )
    boot = paired_bootstrap(y_all, p_all, {"PR-AUC": average_precision_score}, N_BOOT, seed=0)
    diffs = []
    for n in list(CONFIGS)[1:]:
        dv = boot[(n, "PR-AUC")] - boot[("XGBoost model", "PR-AUC")]
        lo, hi = interval(dv)
        diffs.append(
            {
                "configuration": n,
                "PR-AUC minus the XGBoost model (95% interval)": f"{dv.mean():+.4f} "
                f"({lo:+.4f} to {hi:+.4f})",
            }
        )

    text = [
        "# Id-neighbour benchmark (dataset_conditional)",
        "",
        "Generated by `scripts/experiments/neighbour_benchmark.py`. **Not a working model.** The "
        "neighbour features use the `Id` of the parts around a part; close-`Id` neighbours that "
        "start at the same time are copies of the same part's record (leakage risk 11). No "
        "selection decision rests on this table. Rolling folds over train and valid parts (test "
        f"not read); XGBoost on every failure plus {SAMPLE_PASS_PCT}% of the passes, three seeds "
        "averaged, odds-corrected.",
        "",
        "## No model: failure rate of parts whose next neighbour has an Id 1 to 3 higher",
        "",
        md_table(close_table(tl, nb)),
        "",
        "## Models on the rolling folds",
        "",
        md_table(pd.DataFrame(rows)),
        "",
        f"MCC and cost use the theory rule p at least {thr:.2%} (cost {COST_FP} per false alarm, "
        f"{COST_FN} per miss) on odds-corrected probabilities, no tuning, pooled over "
        f"{len(y_all):,} parts and {int(y_all.sum()):,} failures.",
        "",
        f"## PR-AUC against the XGBoost model ({N_BOOT} paired bootstrap resamples of the pooled "
        "parts)",
        "",
        md_table(pd.DataFrame(diffs)),
    ]
    (RESULTS / "neighbour_benchmark.md").write_text("\n".join(text), encoding="utf-8")


if __name__ == "__main__":
    main()

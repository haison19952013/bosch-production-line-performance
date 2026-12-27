"""Week 6.5: Kaggle submission files for the unlabelled test parts (provisional model).

The Kaggle `test_*.csv` parts have no labels; the competition scores a 0/1 `Response` per `Id` by
MCC. This script fits on the train and valid parts only, so our own test split stays unread for the
one-shot test in week 8 (the model is provisional: regenerate it then with the final settings), and
writes:

  submission_S_rule.csv                  XGBoost model, flag a part when the odds-corrected
                                         probability is at least 10/510 (the cost rule, no tuning)
  submission_S_mcc.csv                   XGBoost model, the threshold that maximises MCC on the
                                         pooled rolling-fold predictions
  submission_N_dataset_conditional.csv   neighbour model (XGBoost model + Id-neighbour features),
                                         cost rule. Uses the `Id` adjacency of record copies
                                         (leakage risk 11): a benchmark for the Kaggle split, not a
                                         production model.

The XGBoost model = route flag, 51 route counts, the categorical columns (levels fitted on the fit
parts). Features for the Kaggle parts come from the same code as training. XGBoost on every failure
plus 10% of the passes, three seeds averaged, odds-corrected. Each file is checked against
`sample_submission.csv`. Kaggle's split is interleaved in time with the training parts, so its score
is closest to a random split of our labelled data (docs/results/split_comparison.md), not to the
rolling folds.

Writes data/submissions/*.csv (git-ignored) and docs/results/kaggle_submission.md.

Usage: uv run python scripts/experiments/kaggle_submission.py
"""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef

from src.config import COST_FN, COST_FP
from src.features.featurize import add_route_flag
from src.features.tables import (
    SAMPLE_PASS_PCT,
    category_value_counts,
    counts_with_flag,
    fit_category_codes,
    keep_part_sql,
    load_category_codes,
    load_features,
    load_ids,
)
from src.metrics import best_mcc_threshold, cost_at
from src.model.calibration import theory_threshold
from src.my_dirs import DATA, PARQUET, RESULTS, raw_csv
from src.research.fold_data import load_fold_data
from src.research.fold_models import score_seeds
from src.research.neighbours import nb_columns
from src.research.reporting import md_table
from src.splits import assert_no_test, load_timeline, rolling_folds

MIN_COUNT = 100
SEEDS = (0, 1, 2)
OUT = DATA / "submissions"
TEST_CATEGORICAL = PARQUET / "test_categorical.parquet"


def part_only(x_counts: pd.DataFrame, cat: pd.DataFrame) -> pd.DataFrame:
    x_counts = x_counts.reset_index(drop=True)  # align on position, not on the Id index
    return pd.concat([x_counts[["route_flag"]], x_counts.filter(like="cnt_"), cat], axis=1)


def check_format(sub: pd.DataFrame, sample: pd.DataFrame) -> None:
    assert list(sub.columns) == ["Id", "Response"]
    assert len(sub) == len(sample) and (sub.Id.to_numpy() == sample.Id.to_numpy()).all()
    assert set(sub.Response.unique()) <= {0, 1}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(raw_csv("sample_submission"))
    tl = load_timeline()
    ids, labels = tl.Id.to_numpy(), tl.split.to_numpy()
    fit_pos = np.flatnonzero(
        tl.split.isin(["train", "valid"]).to_numpy() & tl.t_min.notna().to_numpy()
    )
    assert_no_test(labels[fit_pos])
    fit_ids = ids[fit_pos]

    cnt = counts_with_flag()
    nb_lab = pd.read_parquet(PARQUET / "neighbour_features.parquet").set_index("Id")
    nb_test = pd.read_parquet(PARQUET / "test_neighbour_features.parquet").set_index("Id")
    nb_cols = nb_columns("full")

    # --- candidate categorical columns: the earliest rolling fold's training parts
    folds = rolling_folds(tl)
    candidates = list(fit_category_codes(category_value_counts(ids[folds[0].train]), MIN_COUNT))

    # --- thresholds from the rolling folds (the model) : pooled odds-corrected probabilities
    t0 = time.time()
    ys, ps = [], []
    for f in folds:
        assert_no_test(labels[f.train])
        assert_no_test(labels[f.evaluate])
        d = load_fold_data(f, ids, [], cnt, candidates, MIN_COUNT)
        a, b = part_only(d.x_train, d.cat_train), part_only(d.x_eval, d.cat_eval)
        ps.append(score_seeds(a, d.y_train, b, d.scale_pos_weight, seeds=SEEDS))
        ys.append(d.y_eval)
    y_roll, p_roll = np.concatenate(ys), np.concatenate(ps)
    thr_rule = theory_threshold(COST_FP, COST_FN)
    thr_mcc, mcc_roll = best_mcc_threshold(y_roll, p_roll)
    print(
        f"rolling folds done ({time.time() - t0:.0f}s); MCC-best threshold {thr_mcc:.4f}",
        flush=True,
    )

    # --- final fit on the fit parts, features for the Kaggle test parts
    t0 = time.time()
    levels = fit_category_codes(category_value_counts(fit_ids, columns=candidates), MIN_COUNT)
    keep = keep_part_sql(SAMPLE_PASS_PCT, "n")
    x_fit, y_fit, _ = load_features(keep, [], cnt, fit_ids)
    ids_fit = load_ids(keep, fit_ids)
    cat_fit = load_category_codes(ids_fit, levels)
    spw = float((len(y_fit) - y_fit.sum()) / y_fit.sum())

    test_counts = add_route_flag(
        pd.read_parquet(PARQUET / "test_station_counts.parquet").set_index("Id")
    )
    test_ids = sample.Id.to_numpy()
    test_counts = test_counts.loc[test_ids]
    cat_test = load_category_codes(test_ids, levels, path=TEST_CATEGORICAL)
    a, b = part_only(x_fit, cat_fit), part_only(test_counts, cat_test)
    p_s = score_seeds(a, y_fit, b, spw, seeds=SEEDS)
    an = pd.concat([a, nb_lab.loc[ids_fit, nb_cols].reset_index(drop=True)], axis=1)
    bn = pd.concat([b, nb_test.loc[test_ids, nb_cols].reset_index(drop=True)], axis=1)
    p_n = score_seeds(an, y_fit, bn, spw, seeds=SEEDS)
    print(f"final fits done ({time.time() - t0:.0f}s)", flush=True)

    files = {
        "submission_S_rule.csv": (p_s >= thr_rule, "XGBoost model, cost rule"),
        "submission_S_mcc.csv": (p_s >= thr_mcc, "XGBoost model, MCC-best rolling threshold"),
        "submission_N_dataset_conditional.csv": (p_n >= thr_rule, "neighbour model, cost rule"),
    }
    rows = []
    for name, (flag, desc) in files.items():
        sub = pd.DataFrame({"Id": test_ids, "Response": flag.astype("int8")})
        check_format(sub, sample)
        sub.to_csv(OUT / name, index=False)
        rows.append(
            {
                "file": f"data/submissions/{name}",
                "model and rule": desc,
                "parts": f"{len(sub):,}",
                "flagged": f"{int(flag.sum()):,}",
                "flag rate": f"{flag.mean():.3%}",
            }
        )

    # what the same rules scored on the rolling folds (the model only; the neighbour model has no
    # honest rolling number)
    cost_none = y_roll.sum() * COST_FN
    c_rule = cost_at(y_roll, p_roll, thr_rule, COST_FP, COST_FN) / cost_none
    c_mcc = cost_at(y_roll, p_roll, thr_mcc, COST_FP, COST_FN) / cost_none
    roll = pd.DataFrame(
        [
            {
                "rule": f"cost rule p >= {thr_rule:.2%}",
                "flag rate": f"{(p_roll >= thr_rule).mean():.3%}",
                "MCC": f"{matthews_corrcoef(y_roll, p_roll >= thr_rule):.3f}",
                "cost vs nothing": f"{c_rule:.1%}",
            },
            {
                "rule": f"MCC-best p >= {thr_mcc:.2%}",
                "flag rate": f"{(p_roll >= thr_mcc).mean():.3%}",
                "MCC": f"{mcc_roll:.3f}",
                "cost vs nothing": f"{c_mcc:.1%}",
            },
        ]
    )
    text = [
        "# Kaggle test submission files (provisional)",
        "",
        "Generated by `scripts/experiments/kaggle_submission.py`. The Kaggle `test_*.csv` parts "
        "have no labels; the competition scores a 0/1 `Response` per `Id` by MCC. Fitted on the "
        f"train and valid parts only ({len(fit_ids):,} parts; our own test split was not read, "
        "so it stays available for the one-shot test in week 8). Provisional: regenerate with "
        "the final settings in week 8. Files are in `data/submissions/` (git-ignored) and "
        "were checked against `sample_submission.csv` (same Ids in the same order, only 0 and 1).",
        "",
        md_table(pd.DataFrame(rows)),
        "",
        "**The XGBoost model** is the part-only model (route flag, 51 route counts, categorical "
        "columns). "
        "**The neighbour model** also uses the `Id` adjacency of record copies (leakage risk 11); "
        "it is a "
        "dataset-conditional benchmark for Kaggle's interleaved split and must not be read as "
        "a production model.",
        "",
        "## Thresholds, from the rolling time-ordered folds (XGBoost model, pooled)",
        "",
        md_table(roll),
        "",
        "What to expect: Kaggle's split is interleaved in time with the training parts, so "
        "compare with the random-split rows of `split_comparison.md` (the XGBoost model: MCC about "
        "0.14 at the "
        "cost rule; the neighbour model: about 0.26), not with the rolling folds. The returned "
        "Kaggle score is an "
        "external check and must never drive a model choice.",
    ]
    (RESULTS / "kaggle_submission.md").write_text("\n".join(text), encoding="utf-8")


if __name__ == "__main__":
    main()

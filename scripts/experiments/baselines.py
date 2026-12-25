"""Week 2 baselines: majority class, logistic regression on station counts, default XGBoost.

Training uses the part of the 10% working sample that lies in the TRAIN time split.
Scoring uses the FULL, unsampled valid and test splits (same holdout for every model).
Thresholds are chosen on valid and reported on test. Costs are the Scania challenge's
10 per false alarm and 500 per missed failure: an assumption, Bosch publishes none.

Writes docs/results/baselines.md and data/parquet/baseline_scores.parquet.

Usage: uv run python scripts/experiments/baselines.py
"""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, matthews_corrcoef
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import COST_FN, COST_FP
from src.metrics import (
    best_cost_threshold,
    best_mcc_threshold,
    cost_at,
    precision_at_rate,
    recall_at_rate,
)
from src.my_dirs import PARQUET, RESULTS
from src.research.reporting import md_table

NUMERIC = PARQUET / "train_numeric.parquet"
SAMPLE = PARQUET / "train_numeric_sample10.parquet"
COUNTS = PARQUET / "station_counts.parquet"
SPLIT = PARQUET / "split.parquet"
SCORES = PARQUET / "baseline_scores.parquet"
REPORT = RESULTS / "baselines.md"

RATES = (0.01, 0.05)
SEED = 0


def score_xgboost(split: pd.Series, train_ids: np.ndarray) -> pd.Series:
    """Default XGBoost on all 968 numeric features (NaN handled natively)."""
    feats = [c for c in pq.ParquetFile(NUMERIC).schema_arrow.names if c not in ("Id", "Response")]
    tr = pd.read_parquet(SAMPLE)
    tr = tr[tr.Id.isin(train_ids)]
    print(
        f"xgboost: training on {len(tr):,} parts, {int(tr.Response.sum()):,} failures", flush=True
    )
    model = XGBClassifier(random_state=SEED)  # defaults on purpose: this is a baseline
    model.fit(tr[feats].astype("float32"), tr.Response)
    del tr
    ids, scores = [], []
    for b in pq.ParquetFile(NUMERIC).iter_batches(batch_size=50_000):
        df = b.to_pandas()
        keep = split.reindex(df.Id).isin(["valid", "test"]).to_numpy()
        if keep.any():
            ids.append(df.Id[keep].to_numpy())
            scores.append(model.predict_proba(df.loc[keep, feats].astype("float32"))[:, 1])
    return pd.Series(np.concatenate(scores), index=np.concatenate(ids), name="xgboost")


def score_logistic(split: pd.Series, train_ids: np.ndarray) -> pd.Series:
    """Logistic regression on per-station measurement counts (+ total), scaled on train."""
    counts = pd.read_parquet(COUNTS).set_index("Id")
    y = pd.read_parquet(SPLIT).set_index("Id").Response
    tr = counts.loc[train_ids]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED))
    model.fit(tr, y.loc[tr.index])
    rest = counts[split.reindex(counts.index).isin(["valid", "test"])]
    return pd.Series(model.predict_proba(rest)[:, 1], index=rest.index, name="logistic")


def evaluate(name: str, y: pd.DataFrame, s: pd.DataFrame) -> dict:
    """y, s: columns valid/test arrays. Thresholds come from valid only."""
    yv, yt, sv, st = y["valid"], y["test"], s["valid"], s["test"]
    thr_m, mcc_v = best_mcc_threshold(yv, sv)
    thr_c, cost_v = best_cost_threshold(yv, sv, COST_FP, COST_FN)
    tn, fp, fn, tp = confusion_matrix(yt, st >= thr_m, labels=[0, 1]).ravel()
    row = {
        "model": name,
        "pr_auc_valid": average_precision_score(yv, sv),
        "pr_auc_test": average_precision_score(yt, st),
        "thr_mcc": thr_m,
        "mcc_valid": mcc_v,
        "mcc_test": matthews_corrcoef(yt, st >= thr_m),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "thr_cost": thr_c,
        "cost_valid": cost_v,
        "cost_test": cost_at(yt, st, thr_c, COST_FP, COST_FN),
    }
    for r in RATES:
        row[f"recall@{r:.0%}"] = recall_at_rate(yt, st, r)
        row[f"precision@{r:.0%}"] = precision_at_rate(yt, st, r)
    return row


def main() -> None:
    d = pd.read_parquet(SPLIT).set_index("Id")
    split, y = d.split, d.Response
    sample_ids = pd.read_parquet(SAMPLE, columns=["Id"]).Id
    train_ids = sample_ids[split.reindex(sample_ids).eq("train").to_numpy()].to_numpy()

    scores = pd.concat([score_logistic(split, train_ids), score_xgboost(split, train_ids)], axis=1)
    scores.insert(0, "majority", 0.0)  # "pass" for every part
    scores = scores.join(d[["Response", "split"]])
    scores.to_parquet(SCORES)

    sub = {k: scores[scores.split == k] for k in ("valid", "test")}
    rows = []
    for m in ("majority", "logistic", "xgboost"):
        rows.append(
            evaluate(
                m,
                {k: v.Response.to_numpy() for k, v in sub.items()},
                {k: v[m].to_numpy() for k, v in sub.items()},
            )
        )
    r = pd.DataFrame(rows).set_index("model")
    write_report(r, sub, int(len(train_ids)), int(y.loc[train_ids].sum()))
    print(r.round(4).T.to_string())


def write_report(r: pd.DataFrame, sub: dict, n_train: int, n_train_fail: int) -> None:
    prev = {k: v.Response.mean() for k, v in sub.items()}
    n_pos, n_all = int(sub["test"].Response.sum()), len(sub["test"])
    cost_none = n_pos * COST_FN
    cost_all = (n_all - n_pos) * COST_FP
    f = lambda v, p=4: f"{v:.{p}f}"  # noqa: E731

    t1 = pd.DataFrame(
        {
            "model": r.index,
            "PR-AUC valid": [f(v) for v in r.pr_auc_valid],
            "PR-AUC test": [f(v) for v in r.pr_auc_test],
            "MCC valid": [f(v) for v in r.mcc_valid],
            "MCC test": [f(v) for v in r.mcc_test],
            "threshold": [f"{v:.4g}" for v in r.thr_mcc],
        }
    )
    t2 = pd.DataFrame(
        {
            "model": r.index,
            **{
                f"{kind}@{x:.0%} alerts": [
                    "n/a" if m == "majority" else f(v, 3) for m, v in r[f"{kind}@{x:.0%}"].items()
                ]
                for kind in ("recall", "precision")
                for x in RATES
            },
        }
    )
    t3 = pd.DataFrame(
        {
            "model": r.index,
            "TP": r.tp.astype(int),
            "FP": r.fp.astype(int),
            "FN": r.fn.astype(int),
            "TN": r.tn.astype(int),
        }
    )
    t4 = pd.DataFrame(
        {
            "model": r.index,
            "threshold": [f"{v:.4g}" for v in r.thr_cost],
            "cost valid": [f"{v:,.0f}" for v in r.cost_valid],
            "cost test": [f"{v:,.0f}" for v in r.cost_test],
            "vs flag nothing": [f"{v / cost_none:.1%}" for v in r.cost_test],
        }
    )
    text = [
        "# Week 2 baselines",
        "",
        "Generated by `scripts/experiments/baselines.py`. "
        "Same split, same unsampled holdout for every model.",
        "",
        "## Setup",
        "",
        f"- Training: {n_train:,} parts ({n_train_fail:,} failures) = the 10% working sample "
        "restricted to the train time split. Models never see valid or test parts.",
        f"- Scoring: full, unsampled valid ({len(sub['valid']):,} parts, prevalence "
        f"{prev['valid']:.3%}) and test ({n_all:,} parts, prevalence {prev['test']:.3%}).",
        "- Thresholds are chosen on valid and applied unchanged to test.",
        "- **Prevalence differs between valid and test, so PR-AUC is not comparable across "
        "them.** Compare models within a split.",
        "- majority = predict pass for every part. logistic = logistic regression on the 50 "
        "per-station counts and their total, scaled on train. xgboost = default `XGBClassifier` "
        "on all 968 numeric features.",
        f"- Costs (assumption, from the Scania APS challenge): {COST_FP} per false alarm, "
        f"{COST_FN} per missed failure.",
        "",
        "## PR-AUC and MCC",
        "",
        "MCC uses the threshold that maximised MCC on valid.",
        "",
        md_table(t1),
        "",
        "## Recall and precision at a fixed alert rate (test)",
        "",
        "Inspect the top 1% or 5% of parts by score.",
        "",
        md_table(t2),
        "",
        "## Confusion matrix on test (valid-chosen MCC threshold)",
        "",
        md_table(t3),
        "",
        "## Expected cost",
        "",
        f"Threshold chosen on valid to minimise cost. On test, flagging nothing costs "
        f"{cost_none:,} and flagging every part costs {cost_all:,}.",
        "",
        md_table(t4),
        "",
        "## Limits of these numbers",
        "",
        "- One run, no confidence intervals (bootstrap comes in week 8). Test has only "
        f"{n_pos:,} failures, so small differences between models are within noise.",
        "- majority has no ranking, so alert-rate metrics are `n/a` for it.",
        "- The models use different features (route counts vs all 968 measurements), so a "
        "comparison does not isolate the model type.",
        "- Scores fall from valid to test for every model. Prevalence changed (valid vs test) "
        "and the failure rate varies over time, so a threshold tuned on valid does not carry "
        "over cleanly. Do not claim causes; the features are anonymized.",
        "- Probabilities come from a model trained on a 5.5% failure sample, so they are "
        "inflated and uncalibrated. Only the ranking and the chosen thresholds are used here.",
        "",
    ]
    REPORT.write_text("\n".join(text), encoding="utf-8")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()

"""NVIDIA Kumo Tabular on the unlabelled Kaggle test parts, to compare its score with the model.

The setting of week 7.4: large model, 100 columns, 8 draws of 60,000 parts. The columns and the
draws come from the train and valid parts only, the same parts the XGBoost model was fitted on for
its file (kaggle_submission_v3.py), so our own test split stays unread. As for the XGBoost model,
two files:

  submission_K74_rule.csv   flagged when the corrected probability is at least 10/510 (cost rule)
  submission_K74_mcc.csv    flagged above the threshold with the best MCC on the rolling folds

The Kaggle parts are spread over the whole period, between the training parts. The score is an
external check and never drives a model choice; the no-go of week 7.4 stands.

Usage:
    uv run python scripts/experiments/kumo_submission.py prepare               # about 2 minutes
    uv run --script scripts/experiments/kumo_score.py kaggle --size large --draws 8
    uv run python scripts/experiments/kumo_submission.py write
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef

from src.config import COST_FN, COST_FP
from src.features.featurize import FeatureSpec
from src.features.tables import raw_numeric_columns
from src.metrics import best_mcc_threshold, cost_at
from src.model.calibration import odds_correction, theory_threshold
from src.model.working_model import POOL_PCT
from src.my_dirs import DATA, PARQUET, RESULTS, raw_csv
from src.research.context import draw_context, pool_table
from src.research.kaggle import test_part_features, write_submission
from src.research.reporting import md_table
from src.splits import assert_no_test, load_timeline, pool_positions

FOLDER = PARQUET / "kumo" / "kaggle"
COLUMNS, SIZE, DRAWS = 100, 60_000, 8


def prepare() -> None:
    tl = load_timeline()
    rows = pool_positions(tl)
    assert_no_test(tl.split.to_numpy()[rows])
    x, y, _, levels, offered = pool_table(tl, tl.Id.to_numpy()[rows], COLUMNS)
    top = list(x.columns)
    draws = [draw_context(y, SIZE, seed) for seed in range(DRAWS)]

    raw = set(raw_numeric_columns())
    spec = FeatureSpec(
        raw_numeric_columns(),
        [c for c in top if c in raw],
        {c: v for c, v in levels.items() if f"cat_{c}" in top},
    )
    ids, parts = zip(*((i, f[top]) for i, f in test_part_features(spec)), strict=True)
    query = pd.concat(parts, ignore_index=True)
    if (query.dtypes != x.dtypes).any():
        raise ValueError("the Kaggle parts have other column types than the training parts")
    FOLDER.mkdir(parents=True, exist_ok=True)
    np.save(FOLDER / "ids.npy", np.concatenate(ids))
    query.to_parquet(FOLDER / "query.parquet", index=False)
    x.assign(Response=y).to_parquet(FOLDER / "pool.parquet", index=False)
    np.save(FOLDER / "draws.npy", np.stack([r for r, _ in draws]))
    info = {
        "columns_offered": offered,
        "columns": top,
        "categorical": [c for c in top if c.startswith("cat_")],
        "pass_share": draws[0][1] * POOL_PCT / 100,
        "training_parts": len(rows),
        "failures": int(y.sum()),
        "evaluation_parts": len(query),
    }
    (FOLDER / "info.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    print({k: v for k, v in info.items() if k not in ("columns", "categorical")})


def copies(kumo: pd.Series) -> pd.DataFrame:
    """How many flagged Kaggle parts have a copy with a known result in the training parts.

    Copy: same start time and an Id at most 3 away (leakage risk 11). Read after the scores came
    back, to explain them; used for nothing else. ``kumo`` is true or false per Id.
    """
    s = pd.read_csv(DATA / "submissions" / "submission_S81_mcc.csv").set_index("Id").Response == 1
    k = kumo.loc[s.index].to_numpy()
    s, ids = s.to_numpy(), s.index.to_numpy()
    start = pd.read_parquet(PARQUET / "test_date_summary.parquet", columns=["Id", "t_min"])
    start = start.set_index("Id").t_min.loc[ids].to_numpy()
    tl = load_timeline()
    pool = tl.iloc[pool_positions(tl)].set_index("Id")
    found, failed = np.zeros(len(ids), dtype=bool), np.zeros(len(ids), dtype=bool)
    for d in (-3, -2, -1, 1, 2, 3):
        other = pool.reindex(ids + d)
        same = other.t_min.to_numpy() == start
        found |= same
        failed |= same & (other.Response.to_numpy() == 1)
    groups = {
        "all Kaggle parts": np.ones(len(ids), dtype=bool),
        "flagged by the XGBoost model and Kumo": s & k,
        "flagged only by the XGBoost model": s & ~k,
        "flagged only by Kumo": k & ~s,
    }
    return pd.DataFrame(
        {
            "group": n,
            "parts": f"{m.sum():,}",
            "have a copy in the training parts": f"{found[m].mean():.1%}",
            "the copy failed": f"{failed[m].mean():.1%} ({failed[m].sum():,})",
        }
        for n, m in groups.items()
    )


def write() -> None:
    info = json.loads((FOLDER / "info.json").read_text(encoding="utf-8"))
    raw = [np.load(FOLDER / f"kumo_large_draw_{d}.npz")["p"] for d in range(DRAWS)]
    mean = np.stack(raw).astype("float64").mean(axis=0)
    p = pd.Series(odds_correction(mean, info["pass_share"], 1.0), index=np.load(FOLDER / "ids.npy"))
    folds = pd.read_parquet(PARQUET / "kumo" / "fold_scores.parquet")
    y, known = folds.Response.to_numpy(), folds.kumo.to_numpy()
    sample_ids = pd.read_csv(raw_csv("sample_submission")).Id
    rows = []
    for name, cut in (
        ("rule", theory_threshold(COST_FP, COST_FN)),
        ("mcc", best_mcc_threshold(y, known)[0]),
    ):
        file = f"submission_K74_{name}.csv"
        back = write_submission(p >= cut, sample_ids, DATA / "submissions" / file)
        cost = cost_at(y, known, cut, COST_FP, COST_FN) / (y.sum() * COST_FN)
        rows.append(
            {
                "file": file,
                "threshold": f"p >= {cut:.2%}",
                "flagged": f"{back.Response.sum():,} ({back.Response.mean():.3%})",
                "flagged, rolling folds": f"{(known >= cut).mean():.3%}",
                "MCC, rolling folds": f"{matthews_corrcoef(y, known >= cut):.3f}",
                "cost vs nothing, rolling": f"{cost:.1%}",
            }
        )
    text = [
        "# Kaggle submission files of NVIDIA Kumo Tabular (week 7.4)",
        "",
        "Generated by `scripts/experiments/kumo_submission.py`. Large model, "
        f"{len(info['columns'])} columns, {DRAWS} draws of {SIZE:,} parts, all from the train and "
        f"valid parts ({info['training_parts']:,} parts, {info['failures']:,} failures); our own "
        f"test split was not read. {len(p):,} Kaggle parts, mean prediction {p.mean():.3%}.",
        "",
        md_table(pd.DataFrame(rows)),
        "",
        "The MCC threshold comes from the rolling folds, so its rolling MCC is slightly "
        "optimistic. Scores are not shifted to the recent failure rate, as for the files of the "
        "XGBoost model. "
        "The Kaggle score is an external check and never drives a model choice.",
        "",
        "## Does Kumo recognize copies?",
        "",
        "Kaggle split the parts at random, so a test part can have a copy with a known result "
        "among the training parts (same start time, Id at most 3 away; leakage risk 11). Files "
        "with the MCC threshold:",
        "",
        md_table(copies(p >= cut)),
        "",
        "Most parts that only Kumo flags have a copy that failed. Kumo reads the labelled parts "
        "when it predicts, so it can recognize a copy. A factory does not have this information, "
        "and the rolling folds keep copies on one side.",
    ]
    (RESULTS / "kaggle_submission_kumo.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["prepare", "write"])
    {"prepare": prepare, "write": write}[ap.parse_args().what]()


if __name__ == "__main__":
    main()

"""Week 6.2: do the categorical columns help? Judged on the rolling time-ordered folds.

Folds: `src.splits.rolling_folds` (test never read). Per fold, everything fitted is fitted on that
fold's training parts only: the categorical levels (a value needs at least 100 training parts,
rarer values become missing; a column needs at least two such levels), and the pass sample.
The list of candidate columns comes from the first fold's training parts (the earliest window),
so no later period influences which columns exist.

Configurations (XGBoost, 10% of passes plus all failures, `scale_pos_weight` = the pass:failure
ratio, subsample and colsample 0.8 so the three seeds differ; raw scores are averaged over the
seeds, then corrected with the odds formula):
  base            route flag + 51 route counts
  base + cat      base + every categorical column that passes the fit rule
  base + F3854    base + the single column `L3_S32_F3854`
  working         base + the 702 kept raw columns (the week 4 working model)
  working + cat   working + the categorical columns

Keep rule (docs/roadmap.md): a candidate is kept over its reference if the pooled PR-AUC
difference has a 95% paired-bootstrap interval above 0 AND the candidate is not worse in at
least 3 of the 4 blocks.

Writes docs/results/categorical_folds.md.

Usage: uv run python scripts/experiments/categorical_folds.py
"""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from src.bootstrap import interval, paired_bootstrap
from src.calibration import odds_correction
from src.features import (
    SAMPLE_PASS_PCT,
    category_value_counts,
    counts_with_flag,
    fit_category_codes,
    keep_part_sql,
    kept_columns,
    load_category_codes,
    load_features,
    load_ids,
)
from src.metrics import recall_at_rate
from src.my_dirs import RESULTS
from src.reporting import md_table
from src.splits import assert_no_test, load_timeline, rolling_folds

SEEDS = (0, 1, 2)
MIN_COUNT = 100
N_BOOT = 200
ONE_COLUMN = "cat_L3_S32_F3854"
CONFIGS = {
    "base": ("flag", "counts"),
    "base + cat": ("flag", "counts", "cat"),
    "base + F3854": ("flag", "counts", "one"),
    "working": ("flag", "counts", "raw"),
    "working + cat": ("flag", "counts", "raw", "cat"),
}
# (candidate, reference): the keep rule is applied to each pair
PAIRS = [
    ("base + cat", "base"),
    ("base + F3854", "base"),
    ("working", "base"),
    ("working + cat", "working"),
    ("working + cat", "base + cat"),
]


def frames(x: pd.DataFrame, cat: pd.DataFrame, cols: list[str]) -> dict[str, pd.DataFrame]:
    return {
        "flag": x[["route_flag"]],
        "counts": x[[c for c in x.columns if c.startswith("cnt_")]],
        "raw": x[cols],
        "cat": cat,
        "one": cat[[ONE_COLUMN]] if ONE_COLUMN in cat else cat.iloc[:, :0],
    }


def build(fam: dict[str, pd.DataFrame], names: tuple[str, ...]) -> pd.DataFrame:
    return pd.concat([fam[n] for n in names], axis=1)


def main() -> None:
    tl = load_timeline()
    folds = rolling_folds(tl)
    cols, cnt = kept_columns(), counts_with_flag()
    ids, labels = tl.Id.to_numpy(), tl.split.to_numpy()

    # candidate columns: from the earliest fold's training parts only
    t0 = time.time()
    first = category_value_counts(ids[folds[0].train])
    candidates = list(fit_category_codes(first, MIN_COUNT))
    print(f"{len(candidates)} candidate categorical columns ({time.time() - t0:.0f}s)", flush=True)

    ys, scores, level_rows = [], {n: [] for n in CONFIGS}, []
    flags, cats = [], []
    for f in folds:
        assert_no_test(labels[f.train])
        assert_no_test(labels[f.evaluate])
        t0 = time.time()
        levels = fit_category_codes(
            category_value_counts(ids[f.train], columns=candidates), MIN_COUNT
        )
        keep = keep_part_sql(SAMPLE_PASS_PCT, "n")
        xt, yt, _ = load_features(keep, cols, cnt, ids[f.train])
        ct = load_category_codes(load_ids(keep, ids[f.train]), levels)
        xe, ye, _ = load_features("true", cols, cnt, ids[f.evaluate])
        ce = load_category_codes(ids[f.evaluate], levels)
        spw = float((len(yt) - yt.sum()) / yt.sum())
        ft, fe = frames(xt, ct, cols), frames(xe, ce, cols)
        for name, names in CONFIGS.items():
            a, b = build(ft, names), build(fe, names)
            raw = np.mean(
                [
                    XGBClassifier(
                        random_state=s,
                        scale_pos_weight=spw,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        enable_categorical=True,
                    )
                    .fit(a, yt)
                    .predict_proba(b)[:, 1]
                    for s in SEEDS
                ],
                axis=0,
            )
            scores[name].append(odds_correction(raw, SAMPLE_PASS_PCT / 100, spw))
        ys.append(ye)
        flags.append(xe["route_flag"].to_numpy())
        cats.append(ce)
        level_rows.append(
            {
                "fold": f.name,
                "candidate columns": len(candidates),
                "columns kept by the fit rule": len(levels),
                "has L3_S32_F3854": ONE_COLUMN.removeprefix("cat_") in levels,
            }
        )
        print(f"{f.name} done ({time.time() - t0:.0f}s)", flush=True)
        del xt, xe, ft, fe

    y_all = np.concatenate(ys)
    p_all = {n: np.concatenate(v) for n, v in scores.items()}

    block = pd.DataFrame(
        [
            {
                "configuration": n,
                **{
                    f"block {k + 1}": f"{average_precision_score(ys[k], scores[n][k]):.4f}"
                    for k in range(len(folds))
                },
                "pooled PR-AUC": f"{average_precision_score(y_all, p_all[n]):.4f}",
                "pooled recall@1%": f"{recall_at_rate(y_all, p_all[n], 0.01):.3f}",
                "pooled recall@5%": f"{recall_at_rate(y_all, p_all[n], 0.05):.3f}",
            }
            for n in CONFIGS
        ]
    )
    prev = pd.DataFrame(
        {
            "block": [f"block {k + 1}" for k in range(len(folds))],
            "parts": [f"{len(y):,}" for y in ys],
            "failures": [int(y.sum()) for y in ys],
            "prevalence": [f"{y.mean():.3%}" for y in ys],
        }
    )

    boot = paired_bootstrap(y_all, p_all, {"PR-AUC": average_precision_score}, N_BOOT, seed=0)
    rule_rows = []
    for cand, ref in PAIRS:
        d = boot[(cand, "PR-AUC")] - boot[(ref, "PR-AUC")]
        lo, hi = interval(d)
        wins = sum(
            average_precision_score(ys[k], scores[cand][k])
            >= average_precision_score(ys[k], scores[ref][k])
            for k in range(len(folds))
        )
        keep_it = lo > 0 and wins >= 3
        rule_rows.append(
            {
                "candidate": cand,
                "reference": ref,
                "pooled difference (95% interval)": f"{d.mean():+.4f} ({lo:+.4f} to {hi:+.4f})",
                "blocks not worse": f"{wins} of {len(folds)}",
                "keep rule": "keep" if keep_it else "not kept",
            }
        )

    # failure rate by level of the one column, in the evaluation blocks, inside the flagged route
    cat_all = pd.concat(cats, ignore_index=True)
    flag_all = np.concatenate(flags)
    lvl = None
    if ONE_COLUMN in cat_all:
        d = pd.DataFrame(
            {
                "level": cat_all[ONE_COLUMN].astype("object").fillna("missing"),
                "y": y_all,
                "route": flag_all,
            }
        )
        lvl = (
            d[d.route == 1]
            .groupby("level")
            .y.agg(parts="size", failures="sum", rate="mean")
            .sort_values("parts", ascending=False)
            .head(10)
            .reset_index()
        )
        lvl["rate"] = lvl.rate.map("{:.1%}".format)

    text = [
        "# Categorical columns on the rolling folds",
        "",
        "Generated by `scripts/experiments/categorical_folds.py`. Folds from "
        "`src.splits.rolling_folds` (train and valid parts only; test is not read). Levels are "
        f"fitted per fold on that fold's training parts (at least {MIN_COUNT} parts per level, "
        "at least two levels per column; rarer values become missing). XGBoost on every failure "
        f"plus {SAMPLE_PASS_PCT}% of the passes, `scale_pos_weight` = the pass:failure ratio, "
        "subsample and colsample 0.8, three seeds averaged, odds-corrected before pooling.",
        "",
        "## Blocks",
        "",
        md_table(prev),
        "",
        "## PR-AUC per block and pooled",
        "",
        md_table(block),
        "",
        "Block prevalence differs a lot between blocks, so compare configurations within a "
        "column, not across blocks. Pooled numbers concatenate corrected probabilities.",
        "",
        f"## Keep rule ({N_BOOT} paired bootstrap resamples of the pooled evaluation parts)",
        "",
        md_table(pd.DataFrame(rule_rows)),
        "",
        "Keep = the pooled interval is above 0 and the candidate is not worse in at least 3 "
        "of 4 blocks.",
        "",
        "## Columns kept per fold",
        "",
        md_table(pd.DataFrame(level_rows)),
    ]
    if lvl is not None:
        text += [
            "",
            f"## Failure rate by level of `{ONE_COLUMN.removeprefix('cat_')}`, flagged route, "
            "evaluation blocks",
            "",
            md_table(lvl),
        ]
    (RESULTS / "categorical_folds.md").write_text("\n".join(text), encoding="utf-8")


if __name__ == "__main__":
    main()

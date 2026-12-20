"""Week 5: which feature families help? Ablation on VALID only.

Seven families, all built without labels and without absolute time:
  flag      the route flag (visits L3_S32, no measurement at L3_S33)         1 column
  counts    route counts per station                                          51 columns
  raw       the 702 numeric columns kept by the train-only rule              702 columns
  timing    duration, per-station offset and dwell (date_features)           105 columns
  linetime  time on each line and number of stations visited (path_features)   5 columns
  path      the visited-station code as one category; paths seen fewer than
            MIN_PATH_COUNT times in train share one level (path_features)       1 column
  nacols    0/1 flags for "value missing" on the 702 raw columns              702 columns

Configurations: the full set, the full set without each family (leave one out), each family
alone, the route-only base (flag + counts), and the base plus each other family.

Setup as in week 4 (10% sample of train passes, all train failures, scale_pos_weight = the
pass:failure ratio) with one change: subsample=0.8 and colsample_bytree=0.8, so that the three
seeds (0, 1, 2) are different models; default XGBoost ignores the seed. Scores are the mean
over seeds for PR-AUC and recall; the bootstrap resamples valid parts and uses the average
of the three seeds' scores. Test is not used.

Writes docs/results/feature_ablation.md.

Usage: uv run python scripts/experiments/feature_ablation.py
"""

import time

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from src.bootstrap import interval, paired_bootstrap
from src.features import (
    bucket_paths,
    counts_with_flag,
    kept_columns,
    load_features,
    missing_indicators,
    sample_where,
)
from src.metrics import recall_at_rate
from src.my_dirs import PARQUET, RESULTS
from src.reporting import md_table

SEEDS = (0, 1, 2)
PASS_PCT = 10
MIN_PATH_COUNT = 100
N_BOOT = 200
FAMILIES = ("flag", "counts", "raw", "timing", "linetime", "path", "nacols")
BASE = ("flag", "counts")


def ids_for(where: str) -> np.ndarray:
    """Ids of the parts matching ``where`` (same filter and order as ``load_features``)."""
    q = f"""
        select n.Id
        from '{(PARQUET / "train_numeric.parquet").as_posix()}' n
        join '{(PARQUET / "split.parquet").as_posix()}' s using (Id)
        where {where}
        order by n.Id
    """
    return duckdb.connect().execute(q).fetchdf().Id.to_numpy()


def families(where: str, cols: list[str], cnt: pd.DataFrame, paths: pd.DataFrame, timing) -> tuple:
    """Feature frames by family for the parts matching ``where``, plus the labels."""
    x, y, _ = load_features(where, cols, cnt)
    ids = ids_for(where)
    assert len(ids) == len(x)
    raw = x[cols]
    p = paths.loc[ids].reset_index(drop=True)
    fam = {
        "flag": x[["route_flag"]],
        "counts": x[[c for c in cnt.columns if c != "route_flag"]],
        "raw": raw,
        "timing": timing.loc[ids].reset_index(drop=True),
        "linetime": p[[c for c in p.columns if c.startswith("line_dur_")] + ["n_stations"]].astype(
            "float32"
        ),
        "nacols": missing_indicators(raw),
    }
    return fam, p.path_code, y


def configs() -> dict[str, tuple[str, ...]]:
    out = {"full": FAMILIES}
    out.update({f"full minus {f}": tuple(g for g in FAMILIES if g != f) for f in FAMILIES})
    out.update({f"{f} alone": (f,) for f in FAMILIES})
    out["base (flag + counts)"] = BASE
    out.update({f"base + {f}": (*BASE, f) for f in FAMILIES if f not in BASE})
    return out


def assemble(fam: dict[str, pd.DataFrame], path_ids: pd.Series, names: tuple[str, ...]):
    parts = [fam[n] for n in names if n != "path"]
    if "path" in names:
        parts.append(path_ids.to_frame("path_id"))
    return pd.concat(parts, axis=1)


def main() -> None:
    cols, cnt = kept_columns(), counts_with_flag()
    paths = pd.read_parquet(PARQUET / "path_features.parquet").set_index("Id")
    timing = pd.read_parquet(PARQUET / "date_features.parquet").set_index("Id")

    train_ids = ids_for("s.split = 'train'")
    train_codes = paths.loc[train_ids, "path_code"]
    levels = bucket_paths(train_codes, train_codes, MIN_PATH_COUNT)
    n_levels = int(levels.max()) + 1
    cat = pd.CategoricalDtype(categories=list(range(-1, n_levels)))
    print(f"path levels from train: {n_levels} common paths (min count {MIN_PATH_COUNT})")

    def as_cat(codes: pd.Series) -> pd.Series:
        return bucket_paths(codes, train_codes, MIN_PATH_COUNT).astype(int).astype(cat)

    ft, codes_t, yt = families(sample_where("train", PASS_PCT), cols, cnt, paths, timing)
    fv, codes_v, yv = families("s.split = 'valid'", cols, cnt, paths, timing)
    pt, pv = as_cat(codes_t), as_cat(codes_v)
    spw = float((len(yt) - yt.sum()) / yt.sum())
    print(
        f"train sample {len(yt):,} parts ({int(yt.sum())} failures, spw {spw:.1f}); "
        f"valid {len(yv):,} parts ({int(yv.sum())} failures)",
        flush=True,
    )

    results, scores = {}, {}
    for name, names in configs().items():
        t0 = time.time()
        xt, xv = assemble(ft, pt, names), assemble(fv, pv, names)
        per_seed = []
        for seed in SEEDS:
            m = XGBClassifier(
                random_state=seed,
                scale_pos_weight=spw,
                subsample=0.8,
                colsample_bytree=0.8,
                enable_categorical=True,
            ).fit(xt, yt)
            per_seed.append(m.predict_proba(xv)[:, 1])
        ap = [average_precision_score(yv, s) for s in per_seed]
        r1 = [recall_at_rate(yv, s, 0.01) for s in per_seed]
        r5 = [recall_at_rate(yv, s, 0.05) for s in per_seed]
        scores[name] = np.mean(per_seed, axis=0)
        results[name] = {
            "n features": xt.shape[1],
            "PR-AUC mean": float(np.mean(ap)),
            "PR-AUC sd": float(np.std(ap)),
            "recall@1%": float(np.mean(r1)),
            "recall@5%": float(np.mean(r5)),
        }
        print(f"{name}: {results[name]} ({time.time() - t0:.0f}s)", flush=True)
        del xt, xv

    # paired bootstrap on the seed-averaged scores
    boot_names = [n for n in scores if n == "full" or "minus" in n or n.startswith("base")]
    boot = paired_bootstrap(
        yv,
        {n: scores[n] for n in boot_names},
        {"PR-AUC": average_precision_score},
        n_boot=N_BOOT,
        seed=0,
    )

    def diff_row(a: str, b: str, label: str) -> dict:
        dv = boot[(a, "PR-AUC")] - boot[(b, "PR-AUC")]
        lo, hi = interval(dv)
        return {
            "family": label,
            "with": f"{average_precision_score(yv, scores[a]):.4f}",
            "without": f"{average_precision_score(yv, scores[b]):.4f}",
            "difference (95% interval)": f"{dv.mean():+.4f} ({lo:+.4f} to {hi:+.4f})",
            "with is better in": f"{(dv > 0).mean():.0%}",
        }

    drop = pd.DataFrame([diff_row("full", f"full minus {f}", f) for f in FAMILIES])
    add = pd.DataFrame(
        [diff_row(f"base + {f}", "base (flag + counts)", f) for f in FAMILIES if f not in BASE]
    )

    tab = pd.DataFrame(
        [
            {
                "configuration": n,
                "features": r["n features"],
                "PR-AUC (mean of 3 seeds)": f"{r['PR-AUC mean']:.4f}",
                "sd": f"{r['PR-AUC sd']:.4f}",
                "recall@1%": f"{r['recall@1%']:.3f}",
                "recall@5%": f"{r['recall@5%']:.3f}",
            }
            for n, r in results.items()
        ]
    )
    text = [
        "# Feature family ablation (valid only)",
        "",
        "Generated by `scripts/experiments/feature_ablation.py`. XGBoost on the 10% sample of "
        f"train passes plus all failures ({len(yt):,} parts), `scale_pos_weight` {spw:.1f}, "
        "subsample 0.8 and colsample_bytree 0.8 (so the 3 seeds differ), otherwise default. "
        f"Scored on all {len(yv):,} valid parts ({int(yv.sum())} failures, prevalence "
        f"{yv.mean():.3%}); random PR-AUC is about that prevalence. Test is not used. "
        "Families: flag (route flag), counts (51 route counts), raw (702 kept numeric "
        "columns), timing (duration, offsets, dwell), linetime (time per line, stations "
        f"visited), path (visited-station code, {n_levels} common paths, rest pooled; "
        "categorical), nacols (0/1 missing flags of the raw columns).",
        "",
        "## All configurations",
        "",
        md_table(tab),
        "",
        f"## Leave one out: full set against full set without the family ({N_BOOT} paired "
        "bootstrap resamples of valid parts; scores are the average of the 3 seeds)",
        "",
        md_table(drop),
        "",
        "## Add one: route-only base (flag + counts) against base plus the family",
        "",
        md_table(add),
        "",
        "A difference whose interval contains 0 is not evidence that the family helps or "
        "hurts. The bootstrap resamples parts within valid; it does not capture drift "
        "between periods.",
    ]
    (RESULTS / "feature_ablation.md").write_text("\n".join(text), encoding="utf-8")


if __name__ == "__main__":
    main()

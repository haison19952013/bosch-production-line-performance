"""Week 6.4: two leakage demonstrations on Bosch, measured on the rolling time-ordered folds.

A. Selection leakage. Choose the 50 raw columns with the largest univariate |AUC - 0.5|, then fit
   a model on them. Honest: the columns are chosen on the fold's training parts only. Leaky: they
   are chosen on the training parts plus the evaluation block's parts (labels included). The
   model and its training data are identical; only the choice of columns differs. Run in two
   regimes: all of the fold's training failures, and a small one with 200 training failures
   (selection bias grows when failures are few and candidate columns are many).

B. A leaked target encoding. The failure rate of a part's route (its visited-station code),
   computed with the labels of ALL pool parts including the part itself and the evaluation block
   (leaky), against the same encoding from the fold's training parts only, smoothed and computed
   out-of-fold in the training rows (honest). The leaky version is also checked with the signs
   in docs/data/leakage_risks.md: one dominant feature, and a score that is too good.
   (A group failure rate of the parts that start together was tried first and added nothing:
   failures do not cluster enough within a start time for it to leak.)

Test split never read. XGBoost, three seeds averaged, odds-corrected.

Writes docs/results/selection_leakage.md.

Usage: uv run python scripts/experiments/selection_leakage.py
"""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

from src.bootstrap import interval, paired_bootstrap
from src.features import (
    SAMPLE_PASS_PCT,
    category_value_counts,
    counts_with_flag,
    fit_category_codes,
    keep_part_sql,
    kept_columns,
    load_features,
)
from src.fold_data import load_fold_data, score_seeds
from src.metrics import recall_at_rate
from src.my_dirs import PARQUET, RESULTS
from src.reporting import md_table
from src.splits import assert_no_test, load_timeline, rolling_folds

TOP_K = 50
SMALL_FAILURES = 200
SMOOTHING = 20
MIN_COUNT = 100
SEEDS = (0, 1, 2)
N_BOOT = 200


def top_columns(x: pd.DataFrame, y: np.ndarray, cols: list[str], k: int) -> list[str]:
    """The ``k`` columns with the largest |AUC - 0.5| among parts that have a value."""
    score = {}
    for c in cols:
        v = x[c].to_numpy()
        ok = ~np.isnan(v)
        yy = y[ok]
        if ok.sum() >= 100 and 20 <= yy.sum() < len(yy):
            score[c] = abs(roc_auc_score(yy, v[ok]) - 0.5)
    return sorted(score, key=score.get, reverse=True)[:k]


def small_sample(y: np.ndarray, n_fail: int, seed: int) -> np.ndarray:
    """Row positions of ``n_fail`` failures and as many passes as keeps the sample's ratio."""
    rng = np.random.default_rng(seed)
    fail, ok = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    n_pass = int(round(n_fail * len(ok) / len(fail)))
    return np.sort(np.concatenate([rng.choice(fail, n_fail, False), rng.choice(ok, n_pass, False)]))


def honest_encoding(
    path: pd.Series, y: pd.Series, train_ids: np.ndarray, rows: np.ndarray, own: bool
) -> np.ndarray:
    """Smoothed failure rate of the route, from the training parts only.

    ``rows`` are the Ids to encode. For training rows (``own=True``) it is out-of-fold: the
    training parts are split into 5 folds by a hash of ``Id`` and a row is encoded from the other
    four, so its own label never enters its value (a leave-one-out encoding does leak, in
    reverse: it is lower exactly when the part's own label is 1). For evaluation rows the
    statistics of all the training parts are used.
    """
    tr = pd.DataFrame({"path": path.loc[train_ids].to_numpy(), "y": y.loc[train_ids].to_numpy()})
    tr["fold"] = (train_ids.astype("int64") * 2654435761 % 5).astype(int)
    prior = tr.y.mean()
    s, n = tr.groupby("path").y.sum(), tr.groupby("path").y.size()
    p = path.loc[rows].to_numpy()
    ps = pd.Series(p).map(s).fillna(0).to_numpy()
    pn = pd.Series(p).map(n).fillna(0).to_numpy()
    if own:
        fold = (np.asarray(rows).astype("int64") * 2654435761 % 5).astype(int)
        sk = tr.groupby(["path", "fold"]).y.sum()
        nk = tr.groupby(["path", "fold"]).y.size()
        keys = pd.MultiIndex.from_arrays([p, fold])
        ps = ps - sk.reindex(keys).fillna(0).to_numpy()
        pn = pn - nk.reindex(keys).fillna(0).to_numpy()
    return (ps + SMOOTHING * prior) / (pn + SMOOTHING)


def main() -> None:
    tl = load_timeline()
    folds = rolling_folds(tl)
    ids, labels = tl.Id.to_numpy(), tl.split.to_numpy()
    cols, cnt = kept_columns(), counts_with_flag()
    keep = keep_part_sql(SAMPLE_PASS_PCT, "n")
    candidates = list(fit_category_codes(category_value_counts(ids[folds[0].train]), MIN_COUNT))
    pool = tl.set_index("Id")
    in_pool = pool.split.isin(["train", "valid"]) & pool.t_min.notna()
    y_pool = pool.Response.where(in_pool, 0)  # labels outside train and valid are never used
    path = pd.read_parquet(PARQUET / "path_features.parquet", columns=["Id", "path_code"])
    path = path.set_index("Id").path_code.reindex(pool.index)
    # leaky: mean label of every pool part on the same route, the part itself included
    leak_te = y_pool.groupby(path).transform("mean").where(in_pool)

    ys = []
    a_scores = {k: [] for k in ("full honest", "full leaky", "small honest", "small leaky")}
    b_scores = {"S": [], "S + route encoding (leaky)": [], "S + route encoding (honest)": []}
    overlaps, gain_shares = [], []
    for f in folds:
        assert_no_test(labels[f.train])
        assert_no_test(labels[f.evaluate])
        t0 = time.time()

        # --- A. selection leakage
        xt, yt, _ = load_features(keep, cols, cnt, ids[f.train])
        xs, ysamp, _ = load_features(keep, cols, cnt, ids[f.evaluate])
        xe, ye, _ = load_features("true", cols, cnt, ids[f.evaluate])
        ratio = float((len(yt) - yt.sum()) / yt.sum())
        small = small_sample(yt, SMALL_FAILURES, seed=int(f.train[0]) % 1000)
        xts, yts = xt.iloc[small].reset_index(drop=True), yt[small]
        regimes = {
            "full": (xt, yt, ratio),
            "small": (xts, yts, float((len(yts) - yts.sum()) / yts.sum())),
        }
        for regime, (xa, ya, spw) in regimes.items():
            honest = top_columns(xa, ya, cols, TOP_K)
            leaky = top_columns(
                pd.concat([xa, xs], ignore_index=True), np.concatenate([ya, ysamp]), cols, TOP_K
            )
            for name, chosen in (("honest", honest), ("leaky", leaky)):
                a_scores[f"{regime} {name}"].append(
                    score_seeds(xa[chosen], ya, xe[chosen], spw, seeds=SEEDS)
                )
            if regime == "full":
                overlaps.append(len(set(honest) & set(leaky)))
        ys.append(ye)
        del xt, xs, xe, xts

        # --- B. a leaked target encoding
        d = load_fold_data(f, ids, [], cnt, candidates, MIN_COUNT)
        train_ids = ids[f.train]
        base_t = pd.concat(
            [d.x_train[["route_flag"]], d.x_train.filter(like="cnt_"), d.cat_train], axis=1
        )
        base_e = pd.concat(
            [d.x_eval[["route_flag"]], d.x_eval.filter(like="cnt_"), d.cat_eval], axis=1
        )
        te_tr = honest_encoding(path, y_pool, train_ids, d.ids_train, own=True)
        te_ev = honest_encoding(path, y_pool, train_ids, d.ids_eval, own=False)
        feats = {
            "S": (None, None),
            "S + route encoding (leaky)": (
                leak_te.loc[d.ids_train].to_numpy(),
                leak_te.loc[d.ids_eval].to_numpy(),
            ),
            "S + route encoding (honest)": (te_tr, te_ev),
        }
        for name, (ft, fe) in feats.items():
            a, b = base_t, base_e
            if ft is not None:
                a, b = a.assign(route_encoding=ft), b.assign(route_encoding=fe)
            b_scores[name].append(score_seeds(a, d.y_train, b, d.scale_pos_weight, seeds=SEEDS))
        m = XGBClassifier(
            random_state=0,
            scale_pos_weight=d.scale_pos_weight,
            subsample=0.8,
            colsample_bytree=0.8,
            enable_categorical=True,
        ).fit(base_t.assign(route_encoding=leak_te.loc[d.ids_train].to_numpy()), d.y_train)
        imp = pd.Series(m.get_booster().get_score(importance_type="gain"))
        gain_shares.append(float(imp.get("route_encoding", 0) / imp.sum()))
        print(f"{f.name} done ({time.time() - t0:.0f}s)", flush=True)
        del d

    y = np.concatenate(ys)

    def row(label: str, scores: list[np.ndarray]) -> dict:
        p = np.concatenate(scores)
        per = [average_precision_score(yk, pk) for yk, pk in zip(ys, scores, strict=True)]
        return {
            "configuration": label,
            **{f"block {k + 1}": f"{v:.4f}" for k, v in enumerate(per)},
            "pooled PR-AUC": f"{average_precision_score(y, p):.4f}",
            "recall@1%": f"{recall_at_rate(y, p, 0.01):.3f}",
            "recall@3%": f"{recall_at_rate(y, p, 0.03):.3f}",
        }

    a_rows = [
        row("all training failures, chosen inside the training parts", a_scores["full honest"]),
        row("all training failures, chosen with the evaluation labels", a_scores["full leaky"]),
        row(f"{SMALL_FAILURES} training failures, chosen inside", a_scores["small honest"]),
        row(
            f"{SMALL_FAILURES} training failures, chosen with evaluation labels",
            a_scores["small leaky"],
        ),
    ]
    b_rows = [row(k, v) for k, v in b_scores.items()]

    # keep rule for the honest encoding, the only version that could enter the working model
    base, cand = b_scores["S"], b_scores["S + route encoding (honest)"]
    p_pair = {"S": np.concatenate(base), "honest": np.concatenate(cand)}
    boot = paired_bootstrap(y, p_pair, {"ap": average_precision_score}, N_BOOT, seed=0)
    lo, hi = interval(boot[("honest", "ap")] - boot[("S", "ap")])
    diff = average_precision_score(y, p_pair["honest"]) - average_precision_score(y, p_pair["S"])
    not_worse = sum(
        average_precision_score(yk, c) >= average_precision_score(yk, b)
        for yk, b, c in zip(ys, base, cand, strict=True)
    )
    kept = lo > 0 and not_worse >= 3
    text = [
        "# Two leakage demonstrations on Bosch",
        "",
        "Generated by `scripts/experiments/selection_leakage.py`. Rolling folds over train and "
        f"valid parts (test not read); {len(y):,} evaluation parts, {int(y.sum()):,} failures. "
        "Prevalence differs by block, so compare rows within a column.",
        "",
        f"## A. Selection leakage: the {TOP_K} raw columns with the largest |AUC - 0.5|",
        "",
        md_table(pd.DataFrame(a_rows)),
        "",
        f"Columns shared by the honest and the leaky selection per fold (all failures): {overlaps} "
        f"of {TOP_K}. The model and its training data are identical within a regime; only the "
        "choice of columns saw different labels. The models use these columns alone, so all "
        "scores are low.",
        "",
        "## B. A leaked target encoding: failure rate of the part's route",
        "",
        md_table(pd.DataFrame(b_rows)),
        "",
        "Leaky = the mean label of every pool part on the same route, the part itself and the "
        "evaluation block included. Honest = smoothed mean from the fold's training parts only, "
        f"computed out-of-fold in the training rows (smoothing {SMOOTHING}). Share of XGBoost "
        f"gain taken by the leaky feature per fold: {[f'{g:.0%}' for g in gain_shares]}.",
        "",
        f"Keep rule for the honest encoding against S ({N_BOOT} paired bootstrap resamples): "
        f"{diff:+.4f} ({lo:+.4f} to {hi:+.4f}), not worse in {not_worse} of {len(ys)} blocks, "
        f"so it {'passes' if kept else 'does not pass'}.",
        "",
        "Signs of a leak (docs/data/leakage_risks.md): one feature dominates the importance, the "
        "score jumps far beyond everything else tried, and the jump vanishes when the feature is "
        "rebuilt with only data that exists at scoring time.",
    ]
    (RESULTS / "selection_leakage.md").write_text("\n".join(text), encoding="utf-8")


if __name__ == "__main__":
    main()

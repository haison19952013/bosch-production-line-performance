"""Week 7.7: how do the failures that the model misses differ from the failures it finds, and from
passes?

The user's idea: fit an Isolation Forest on failures only, so that the unusual ones stand out, then
compare the groups and look for a new feature. Uses only parts before the first evaluation block, so
that a feature found here could still be tested on all four blocks.

1. Every failure gets a score of the XGBoost model from a model that never saw it or a copy of it.
   "Found" means among the riskiest 3% of the parts.
2. Forest on failures: are the found or the missed failures the unusual ones?
3. Per raw column: the mean of the missed failures minus the mean of the passes that the XGBoost
   model does not flag, in standard deviations. Once over the whole time, and once inside 20 short
   periods, because both the failure rate and the normal values change over time. Differences must
   show in the earlier half of the failures (corrected for the number of columns) and again in the
   later half.

A description; no version of the XGBoost model is chosen from it. Writes
docs/results/failure_groups.md.

Usage: uv run python scripts/experiments/failure_groups.py   (about 1 minute)
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import IsolationForest

from src.features.tables import kept_columns
from src.model.working_model import POOL_PCT, fit
from src.my_dirs import RESULTS
from src.research.forest_features import codes, filled, views
from src.research.reporting import md_table
from src.research.version_test import inner_data

TOP, PERIODS, MIN_FAILURES, MIN_PASSES = 0.03, 20, 5, 50


def unseen_scores(x: pd.DataFrame, y: np.ndarray, start: np.ndarray, folds: int = 5) -> np.ndarray:
    group = pd.factorize(start)[0]
    part = np.random.default_rng(0).permutation(group.max() + 1)[group] % folds
    out = np.empty(len(y))
    for k in range(folds):
        a, b = part != k, part == k
        out[b] = fit(x[a].reset_index(drop=True), y[a], seeds=(0,)).predict(x[b])
    return out


def shift(v: np.ndarray, y: np.ndarray, period: np.ndarray) -> tuple[float, float]:
    """Mean of the failures minus mean of the passes inside each period, in standard deviations.

    Averaged over the periods by the number of failures; also the z value of that average.
    """
    ok = ~np.isnan(v)
    v, y, period = v[ok], y[ok], period[ok]
    n = np.stack([np.bincount(period[y == c], minlength=PERIODS) for c in (0, 1)])
    use = (n[1] >= MIN_FAILURES) & (n[0] >= MIN_PASSES)
    if not use.any() or v.std() == 0:
        return 0.0, 0.0
    total = [np.bincount(period[y == c], v[y == c], PERIODS) for c in (0, 1)]
    gap = (total[1][use] / n[1][use] - total[0][use] / n[0][use]) / v.std()
    value = float(np.average(gap, weights=n[1][use]))
    return value, value * float(np.sqrt(n[1][use].sum()))


def main() -> None:
    d = inner_data(0)
    x, y, start = d.x, d.y, d.start
    weight = np.where(y == 1, 1.0, 100 / POOL_PCT)
    p = unseen_scores(x, y, start)
    order = np.argsort(-p)
    cut = p[order][np.searchsorted(np.cumsum(weight[order]) / weight.sum(), TOP)]
    found, missed, rest = (y == 1) & (p >= cut), (y == 1) & (p < cut), p < cut

    bad = x[y == 1]
    table = filled(bad, codes(bad).min())
    forest_rows = []
    for view, columns in views(x).items():
        forest = IsolationForest(n_estimators=300, max_samples=1_024, random_state=0, n_jobs=8)
        unusual = -forest.fit(table[columns]).score_samples(table[columns])
        low, high = np.quantile(unusual, [0.25, 0.75])
        for name, rows in (("most unusual", unusual >= high), ("most typical", unusual <= low)):
            forest_rows.append(
                {
                    "forest on": "all columns" if view == "all" else "route only",
                    "quarter of the failures": name,
                    "found by the XGBoost model": f"{found[y == 1][rows].mean():.0%}",
                    "special route": f"{bad.route_flag.to_numpy()[rows].mean():.0%}",
                }
            )

    half = np.median(start[y == 1])
    period = np.searchsorted(np.quantile(start, np.linspace(0, 1, PERIODS + 1)[1:-1]), start)
    limit = norm.isf(0.025 / len(kept_columns()))
    rows = []
    for name, per in (("over the whole time", np.zeros_like(period)), ("inside periods", period)):
        z = {}
        for part, sel in (("early", rest & (start <= half)), ("late", rest & (start > half))):
            z[part] = np.array(
                [shift(x[c].to_numpy("float64")[sel], y[sel], per[sel]) for c in kept_columns()]
            )
        first = np.abs(z["early"][:, 1]) > limit
        again = first & (np.abs(z["late"][:, 1]) > 1.96)
        again &= np.sign(z["early"][:, 1]) == np.sign(z["late"][:, 1])
        rows.append(
            {
                "compared": name,
                "columns": len(first),
                "differ in the earlier half": int(first.sum()),
                "again in the later half": int(again.sum()),
                "largest difference, earlier half": f"{np.abs(z['early'][:, 0]).max():.2f} SD",
            }
        )
    text = [
        "# Which failures does the XGBoost model miss, and do they differ from passes? (week 7.7)",
        "",
        "Generated by `scripts/experiments/failure_groups.py`. Only parts before the first "
        f"evaluation block: {y.sum():,} failures and {(y == 0).sum():,} passes (30% of them). "
        f"Among the riskiest {TOP:.0%}, scored by models that never saw the part, are "
        f"{found.sum():,} failures (found); {missed.sum():,} are missed.",
        "",
        "## Isolation Forest fitted on failures only",
        "",
        md_table(pd.DataFrame(forest_rows)),
        "",
        "The XGBoost model finds the unusual failures far more often than the typical ones.",
        "",
        "## Missed failures against passes that the XGBoost model does not flag",
        "",
        "Per raw column, difference of the means. A column counts if it differs in the earlier "
        "half after correction for the number of columns, and again in the later half.",
        "",
        md_table(pd.DataFrame(rows)),
        "",
        "A difference over the whole time that disappears inside short periods comes from the "
        "calendar: some periods have more failures and other normal values. It does not separate "
        "failures from passes made at the same time. Means only: a narrow range of values, like in "
        "the burst at L1_S24 ([s24_burst.md](s24_burst.md)), can stay hidden.",
    ]
    (RESULTS / "failure_groups.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text[2:]))


if __name__ == "__main__":
    main()

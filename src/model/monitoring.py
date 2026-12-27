"""Does a new batch still look like the training parts, and is the model still right?

``train.py`` saves a reference with every model (``build_reference``). ``src/monitor.py`` compares a
batch of new parts with it (``check_batch``), and compares scores with results once those are known
(``check_results``).

The product mix of this factory changes all the time, so the usual limits do not work: PSI above
0.25 holds for more than 100 columns in every real batch (docs/results/monitoring_check.md). A check
only warns when a batch is ``MARGIN`` times further out than the training period ever was. Column
values and station visits are reported (``moved_columns``, ``unusual_stations``) but never warn.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import beta, chi2

from src.features.featurize import FeatureSpec
from src.features.parts import strange_limits
from src.metrics import recall_at_rate
from src.model.operating_point import MIN_SHIFT_PARTS, time_batches

BATCH_PARTS = 14_200  # size of the time batches the limits come from
MIN_BATCHES = 20  # fewer training batches than this give no limits
MIN_PARTS = MIN_SHIFT_PARTS  # smaller batches are measured but never warn
MARGIN = 1.5
MIN_ROUTE_LIMIT = 0.05  # share of parts on a route never seen in training
VALUE_LIMIT = 0.01  # share of parts with a strange number, or with a rare or new code
MIN_FAILURES = 100  # results are judged on the newest parts that hold this many failures
EXPECTED_RECALL = 0.215  # recall of the model in the top 1% on the rolling folds (docs/roadmap.md)
N_BINS = 10
MIN_VALUES = 500  # a column with fewer values in the batch is not compared


@dataclass(frozen=True)
class Check:
    """One line of the report. ``status`` is ok, warn or skipped."""

    name: str
    status: str
    value: float | None
    low: float | None
    high: float | None
    text: str


def psi(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Population stability index between counts ``a`` and ``b``, over the last axis."""
    p, q = _shares(a), _shares(b)
    return ((p - q) * np.log(p / q)).sum(axis=-1)


def ks(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Largest gap between the cumulative shares of ``a`` and ``b`` (KS statistic of the bins)."""
    return np.abs(np.cumsum(_shares(a) - _shares(b), axis=-1)).max(axis=-1)


def _shares(counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, dtype="float64") + 0.5  # an empty bin must not give infinity
    return counts / counts.sum(axis=-1, keepdims=True)


def fit_edges(x: pd.DataFrame, columns: list[str]) -> list[np.ndarray]:
    """Inner bin edges per column: the training deciles, repeated values once."""
    out = []
    for c in columns:
        v = x[c].to_numpy(dtype="float32")
        v = v[~np.isnan(v)]
        cuts = np.quantile(v, np.linspace(0, 1, N_BINS + 1)[1:-1]) if len(v) else []
        out.append(np.unique(np.asarray(cuts, dtype="float32")))
    return out


def count_bins(x: pd.DataFrame, columns: list[str], edges: list[np.ndarray]) -> np.ndarray:
    """How many values of each column fall in each bin; missing values are not counted."""
    out = np.zeros((len(columns), N_BINS), dtype="int64")
    values = x[columns].to_numpy(dtype="float32")
    for j, cuts in enumerate(edges):
        v = values[:, j]
        v = v[~np.isnan(v)]
        out[j] = np.bincount(np.searchsorted(cuts, v, side="right"), minlength=N_BINS)
    return out


def station_columns(x: pd.DataFrame) -> list[str]:
    return [c for c in x.columns if c.startswith("cnt_") and c != "cnt_total"]


def describe(
    parts: pd.DataFrame, x: pd.DataFrame, spec: FeatureSpec, ranges: dict[str, list[float]]
) -> pd.DataFrame:
    """One row per part: its route, and whether it has a strange number or an unknown code.

    ``x`` is ``build_features(parts, spec)``. The route is one bit per station, in the order of
    ``station_columns``.
    """
    visited = x[station_columns(x)].to_numpy() > 0
    low, high = strange_limits(ranges, spec.numeric_columns)
    v = parts[spec.numeric_columns].to_numpy(dtype="float64")
    unknown = np.zeros(len(parts), dtype=bool)
    for c in spec.category_levels:
        unknown |= parts[c].notna().to_numpy() & x[f"cat_{c}"].isna().to_numpy()
    return pd.DataFrame(
        {
            "Id": parts.Id.to_numpy(),
            "route": visited @ (1 << np.arange(visited.shape[1], dtype="int64")),
            "strange": ((v < low) | (v > high)).any(axis=1),
            "unknown_code": unknown,
        }
    )


def build_reference(
    rows: pd.DataFrame,
    t_min: np.ndarray,
    stations: list[str],
    bins: tuple[list[str], list[np.ndarray], np.ndarray],
    threshold: float,
) -> dict:
    """What ``check_batch`` needs to know about the training parts, ready for JSON.

    ``rows`` is ``describe`` of all training parts plus their probability ``p``; ``bins`` holds the
    columns, their edges and their counts. Limits come from time batches of the training period. A
    route counts as new in the batch where it first appears; only the later half of the batches is
    used for that, because at the start everything is new.
    """
    n = max(1, round(len(rows) / BATCH_PARTS))
    batch = time_batches(t_min, n)
    flagged = rows.p >= threshold
    first = pd.Series(batch).groupby(rows.route.to_numpy()).transform("min").to_numpy()
    new = pd.Series(first == batch).groupby(batch).mean()
    visits = pd.DataFrame(_visits(rows.route, len(stations))).groupby(batch).mean()
    mean_p, alert_rate = rows.p.groupby(batch).mean(), flagged.groupby(batch).mean()
    columns, edges, counts = bins
    return {
        "parts": len(rows),
        "batches": n,
        "new_route_max": float(new[new.index >= n // 2].max()),
        "mean_probability": [float(mean_p.min()), float(mean_p.max())],
        "alert_rate": [float(alert_rate.min()), float(alert_rate.max())],
        "stations": {
            s: [float(visits[i].min()), float(visits[i].max())] for i, s in enumerate(stations)
        },
        "routes": sorted(int(r) for r in rows.route.unique()),
        "columns": {
            c: {"edges": [float(v) for v in e], "counts": k.tolist()}
            for c, e, k in zip(columns, edges, counts, strict=True)
        },
    }


def _visits(route: pd.Series, n: int) -> np.ndarray:
    return (route.to_numpy()[:, None] >> np.arange(n)) & 1


def check_batch(rows: pd.DataFrame, reference: dict, threshold: float) -> list[Check]:
    """The checks of one batch that need no results. ``rows`` is ``describe`` plus ``p``."""
    lo_p, hi_p = reference["mean_probability"]
    lo_a, hi_a = reference["alert_rate"]
    new = ~rows.route.isin(reference["routes"])
    found = [
        ("new routes", new.mean(), 0, max(MIN_ROUTE_LIMIT, MARGIN * reference["new_route_max"]),
         "parts on a route never seen in training; lost station data looks like this"),
        ("strange numbers", rows.strange.mean(), 0, VALUE_LIMIT,
         "parts with a number far outside the training range; look for a changed unit or sensor"),
        ("unknown codes", rows.unknown_code.mean(), 0, VALUE_LIMIT,
         "parts with a code that is rare or new; the model reads it as not measured"),
        ("mean probability", rows.p.mean(), lo_p / MARGIN, hi_p * MARGIN,
         "average failure probability of the model"),
        ("alert rate", (rows.p >= threshold).mean(), lo_a / MARGIN, hi_a * MARGIN,
         f"parts with probability >= {threshold:.2%}, before any shift"),
    ]  # fmt: skip
    why = None
    if len(rows) < MIN_PARTS:
        why = f"{len(rows):,} parts are fewer than {MIN_PARTS:,}"
    elif reference["batches"] < MIN_BATCHES:
        why = "the training period is too short to know what is usual"
    out = []
    for name, value, low, high, text in found:
        status = "skipped" if why else "ok" if low <= value <= high else "warn"
        out.append(Check(name, status, float(value), float(low), float(high), why or text))
    return out


def moved_columns(counts: np.ndarray, reference: dict, top: int = 5) -> list[dict]:
    """The columns whose values differ most from training. Normal in this factory: no warning."""
    names = list(reference["columns"])
    past = np.array([reference["columns"][c]["counts"] for c in names])
    value = np.where(
        (counts.sum(axis=1) >= MIN_VALUES) & (past.sum(axis=1) >= MIN_VALUES),
        psi(counts, past),
        -1.0,
    )
    gap = ks(counts, past)
    order = np.argsort(-value, kind="stable")[:top]
    return [
        {"column": names[j], "psi": float(value[j]), "ks": float(gap[j])}
        for j in order
        if value[j] >= 0
    ]


def unusual_stations(rows: pd.DataFrame, reference: dict) -> list[dict]:
    """Stations visited by a smaller or larger share of parts than in any training batch."""
    share = _visits(rows.route, len(reference["stations"])).mean(axis=0)
    return [
        {"station": s, "share": float(v), "training": [low, high]}
        for (s, (low, high)), v in zip(reference["stations"].items(), share, strict=True)
        if not low <= v <= high
    ]


def poisson_interval(k: int) -> tuple[float, float]:
    """Exact 95% interval of a count."""
    return (chi2.ppf(0.025, 2 * k) / 2 if k else 0.0), chi2.ppf(0.975, 2 * k + 2) / 2


def share_interval(k: int, n: int) -> tuple[float, float]:
    """Exact 95% interval of the share ``k`` of ``n``."""
    low = beta.ppf(0.025, k, n - k + 1) if k else 0.0
    return low, (beta.ppf(0.975, k + 1, n - k) if k < n else 1.0)


def check_results(y: np.ndarray, p: np.ndarray, t_max: np.ndarray) -> list[Check]:
    """Compare probabilities with known results, on the newest parts with ``MIN_FAILURES`` failures.

    A check warns only when its whole 95% interval is outside the limits, because even 100 failures
    leave a lot of chance.
    """
    order = np.argsort(t_max, kind="stable")[::-1]
    y, p = np.asarray(y)[order], np.asarray(p)[order]
    if y.sum() < MIN_FAILURES:
        why = f"only {int(y.sum())} known failures, {MIN_FAILURES} are needed"
        names = ("real against predicted failures", "recall in the top 1%")
        return [Check(n, "skipped", None, None, None, why) for n in names]
    n = int(np.argmax(np.cumsum(y) >= MIN_FAILURES)) + 1
    y, p = y[:n], p[:n]
    failures, expected = int(y.sum()), float(p.sum())
    low, high = (v / expected for v in poisson_interval(failures))
    bad = low > MARGIN or high < 1 / MARGIN
    ratio = Check(
        "real against predicted failures",
        "warn" if bad else "ok",
        failures / expected,
        1 / MARGIN,
        MARGIN,
        f"{failures} real, {expected:.0f} predicted in the newest {n:,} parts "
        f"(95% interval {low:.2f} to {high:.2f})",
    )
    recall = recall_at_rate(y, p, 0.01)
    low, high = share_interval(round(recall * failures), failures)
    found = Check(
        "recall in the top 1%",
        "warn" if high < EXPECTED_RECALL / MARGIN else "ok",
        recall,
        EXPECTED_RECALL / MARGIN,
        1.0,
        f"share of the failures among the 1% riskiest parts (95% interval {low:.2f} to "
        f"{high:.2f}; {EXPECTED_RECALL} on past data)",
    )
    return [ratio, found]

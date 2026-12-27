"""The parts of the final test that decide what a model may know and how it is judged.

``make_period`` cuts one later period into batches and says which results are known at the start of
each. ``check_lock`` stops a run that differs from the approved protocol. The rest turns scores into
alerts, numbers and intervals. ``scripts/experiments/final_test.py`` does the fitting.
"""

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import COST_FN, COST_FP, RECENT_PARTS
from src.metrics import average_precision, recall_at_rate
from src.model.calibration import theory_threshold
from src.model.operating_point import follow_recent_rate, time_batches
from src.my_dirs import ROOT
from src.splits import TEST, TRAIN, VALID, assert_no_test, rolling_folds

BATCH_PARTS = 14_200  # as on the rolling folds and in the replay
CUT = theory_threshold(COST_FP, COST_FN)
LOCKED = ("src", "scripts", "config.json", "uv.lock", "docs/data")  # may not change after approval


@dataclass(frozen=True)
class Period:
    """A later period to score, and every part that finished before or during it.

    ``batch`` is the batch of each part by final check, -1 for parts from before the period.
    ``now`` is the start of each batch.
    """

    parts: pd.DataFrame  # Id, Response, t_min, t_max, ordered by Id
    batch: np.ndarray
    now: np.ndarray
    delay: float

    def known(self, i: int) -> np.ndarray:
        """True for parts whose result is known when batch ``i`` starts."""
        return self.parts.t_max.to_numpy() < self.now[i] - self.delay


def make_period(tl: pd.DataFrame, name: str, batch_parts: int = BATCH_PARTS) -> Period:
    """The valid or the test split as the period to score; all earlier splits come before it."""
    earlier = {VALID: [TRAIN], TEST: [TRAIN, VALID]}[name]
    delay = rolling_folds(tl)[0].delay
    parts = tl[tl.split.isin([*earlier, name]) & tl.t_min.notna()].reset_index(drop=True)
    here = (parts.split == name).to_numpy()
    batch = np.full(len(parts), -1)
    batch[here] = time_batches(parts.t_max[here], max(1, round(here.sum() / batch_parts)))
    now = parts.t_max.groupby(batch).min().loc[0:].to_numpy().copy()
    now[0] = parts.t_min[~here].max()  # the first model knows only what the split allows
    period = Period(parts, batch, now, delay)
    assert_no_test(parts.split.to_numpy()[period.known(0)])
    return period


def check_lock(protocol: Path) -> str:
    """The commit approved in ``protocol``; stops when it is not approved or code changed since."""
    text = protocol.read_text(encoding="utf-8")
    if not re.search(r"^\*\*Status: approved", text, re.MULTILINE):
        raise SystemExit(f"{protocol.name} is not approved")
    found = re.search(r"^\*\*Code commit:\*\* `([0-9a-f]{40})`", text, re.MULTILINE)
    if not found:
        raise SystemExit(f"{protocol.name} names no code commit")
    changed = subprocess.run(["git", "diff", "--quiet", found[1], "--", *LOCKED], cwd=ROOT)
    if changed.returncode:
        raise SystemExit(f"the code or settings differ from commit {found[1][:7]}")
    return found[1]


def shifted(period: Period, p: np.ndarray) -> np.ndarray:
    """Scores ``p`` of the period's parts, each batch shifted to the failure rate known then."""
    batch = period.batch[period.batch >= 0]
    t_max, y = period.parts.t_max.to_numpy(), period.parts.Response.to_numpy()
    out = np.empty(len(p))
    for i, now in enumerate(period.now):
        rows = batch == i
        out[rows] = follow_recent_rate(p[rows], now, t_max, y, period.delay, RECENT_PARTS)[0]
    return out


def outcomes(y: np.ndarray, alert: np.ndarray) -> tuple[int, int, int, int]:
    """Failures caught, false alarms, failures missed, passes left alone."""
    bad = y == 1
    caught, false = int((alert & bad).sum()), int((alert & ~bad).sum())
    return caught, false, int(bad.sum()) - caught, int((~bad).sum()) - false


def relative_cost(y: np.ndarray, alert: np.ndarray, fp: float = COST_FP, fn: float = COST_FN):
    """Cost of the alerts as a share of the cost of flagging nothing."""
    _, false, missed, _ = outcomes(y, alert)
    return (fp * false + fn * missed) / (fn * (y == 1).sum())


def mcc(y: np.ndarray, alert: np.ndarray) -> float:
    tp, fp, fn, tn = map(float, outcomes(y, alert))
    below = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / below if below else 0.0


def numbers(y: np.ndarray, p: np.ndarray, alert: np.ndarray) -> dict[str, float]:
    """The numbers of one model; the first three get intervals."""
    return {
        **with_interval(y, p, alert),
        "recall_1": recall_at_rate(y, p, 0.01),
        "recall_3": recall_at_rate(y, p, 0.03),
        "caught": outcomes(y, alert)[0],
        "false": outcomes(y, alert)[1],
    }


def with_interval(y: np.ndarray, p: np.ndarray, alert: np.ndarray) -> dict[str, float]:
    return {
        "pr_auc": average_precision(y, p),
        "mcc": mcc(y, alert),
        "cost": relative_cost(y, alert),
    }


def resamples(
    y: np.ndarray,
    models: dict[str, tuple[np.ndarray, np.ndarray]],
    t: np.ndarray,
    kind: str,
    reps: int = 1000,
    n_blocks: int = 20,
) -> dict[tuple[str, str], np.ndarray]:
    """``with_interval`` of every model (scores, alerts) on shared resamples.

    ``kind`` is "parts", or "periods" to resample ``n_blocks`` whole periods of ``t``: failures come
    in bursts, so the second is usually wider and more honest.
    """
    rng = np.random.default_rng(0)
    if kind == "periods":
        edges = np.quantile(t, np.linspace(0, 1, n_blocks + 1)[1:-1])
        block = np.searchsorted(edges, t, side="left")
        rows = [np.flatnonzero(block == i) for i in range(n_blocks)]
    out: dict[tuple[str, str], list] = {}
    for _ in range(reps):
        if kind == "periods":
            at = np.concatenate([rows[j] for j in rng.integers(0, n_blocks, n_blocks)])
        else:
            at = rng.integers(0, len(y), len(y))
        for name, (p, alert) in models.items():
            for k, v in with_interval(y[at], p[at], alert[at]).items():
                out.setdefault((name, k), []).append(v)
    return {k: np.array(v) for k, v in out.items()}


def wider(boots: list[np.ndarray]) -> tuple[float, float]:
    """The widest of the 95% intervals of several bootstraps."""
    found = [tuple(np.quantile(b, [0.025, 0.975])) for b in boots]
    return max(found, key=lambda v: v[1] - v[0])

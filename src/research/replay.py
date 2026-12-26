"""Play the past in time order and decide, batch by batch, which model scores the parts.

A model is fitted at the start of every batch beforehand, on the labels known by then. A policy only
chooses between them, so many policies can be compared without fitting again. Every decision uses
only what is known at the start of the batch.
"""

from dataclasses import dataclass

import numpy as np

from src.config import COST_FN, COST_FP
from src.metrics import average_precision
from src.model.monitoring import MIN_FAILURES, check_results


@dataclass(frozen=True)
class Policy:
    """When to retrain. Without ``every`` and ``on_warning`` the first model stays for ever."""

    every: int | None = None  # retrain every so many batches
    on_warning: bool = False  # retrain when the monitor warns
    gate: bool = False  # only if the last results say that retraining would have helped


@dataclass
class Stream:
    """The parts to score, in batches, and what each model gives them.

    ``p[m, j]`` and ``alert[m, j]`` are the probability and the alert of model ``m`` for part ``j``;
    only batches from ``m`` on may be used, because model ``m`` has seen labels of earlier parts.
    ``warned[m, b]`` says whether the checks that need no results warn about batch ``b``.
    """

    batch: np.ndarray
    t_max: np.ndarray
    y: np.ndarray
    now: np.ndarray  # start of each batch
    delay: float
    p: np.ndarray
    alert: np.ndarray
    warned: np.ndarray

    def known(self, i: int, since: int) -> np.ndarray:
        """Parts of batches ``since`` to ``i - 1`` whose label is known when batch ``i`` starts."""
        here = (self.batch >= since) & (self.batch < i)
        return np.flatnonzero(here & (self.t_max < self.now[i] - self.delay))


def cost(y: np.ndarray, alert: np.ndarray) -> float:
    return float(COST_FP * (alert & (y == 0)).sum() + COST_FN * (~alert & (y == 1)).sum())


def monitor_warns(s: Stream, i: int, model: int) -> str:
    """Why the monitor warns at the start of batch ``i`` about the ``model`` in use, or ''.

    Results count only for parts that this model scored: older ones say nothing about it.
    """
    if s.warned[model, i - 1]:
        return "data"
    rows = s.known(i, model)
    checks = check_results(s.y[rows], s.p[model, rows], s.t_max[rows])
    return "results" if any(c.status == "warn" for c in checks) else ""


def gate_opens(s: Stream, i: int, model: int) -> bool:
    """Would a newer model have beaten the one in use on the last known results?

    The newer one is the latest model with ``MIN_FAILURES`` known failures after it was fitted. It
    must have the higher PR-AUC and must not cost more. Closed when there is no such model.
    """
    for newer in range(i - 1, model, -1):
        rows = s.known(i, newer)
        y = s.y[rows]
        if y.sum() >= MIN_FAILURES:
            better = average_precision(y, s.p[newer, rows]) > average_precision(y, s.p[model, rows])
            return better and cost(y, s.alert[newer, rows]) <= cost(y, s.alert[model, rows])
    return False


def replay(s: Stream, policy: Policy) -> tuple[np.ndarray, list[str]]:
    """The model used for each batch, and why it was replaced there ('' when it was kept)."""
    used, reasons = [0], [""]
    for i in range(1, len(s.now)):
        why = "schedule" if policy.every and i % policy.every == 0 else ""
        if not why and policy.on_warning:
            why = monitor_warns(s, i, used[-1])
        if why and policy.gate and not gate_opens(s, i, used[-1]):
            why = ""
        used.append(i if why else used[-1])
        reasons.append(why)
    return np.array(used), reasons

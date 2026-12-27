"""Week 7.7, step 3: does the XGBoost model learn more from significant parts than from random ones?

The user's idea (src/research/significant.py). Settings and columns of the XGBoost model, three
seeds. Versions:

  hard passes      every failure and 5 random passes per failure, then 5 more per failure in each
                   round: half those the model scores highest, half random; at most 35 per failure
  noisy failures   the passes of the XGBoost model, but failures that look like noise count 1/2 or
                   1/4
  both             the two above together

Each has a control: random passes only, the same number of random failures counting less, and both.

Rule, written before the run. Scores are the mean PR-AUC on the last 15% of the training parts:
1. Number of passes: the best round of "hard passes", stopping after two rounds without a gain. The
   control uses the same number. Weight: the better of 1/2 and 1/4; the control uses the same.
2. Only versions that beat their own control can be chosen. The highest of these and the XGBoost
   model is chosen; if that is the XGBoost model, the evaluation blocks are not used.
3. Otherwise one test on the four blocks (src/research/version_test.py), with the control beside it.
   It replaces the XGBoost model if the three conditions of week 7.7 hold and it has a higher PR-AUC
   than its control.

Probabilities on the blocks: the odds are multiplied so that the training parts average the failure
rate of the training period, because the correction of the XGBoost model assumes random passes. The
test split is never read. Writes docs/results/significant_samples.md.

Usage: uv run python scripts/experiments/significant_samples.py   (about 40 minutes)
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.model.working_model import FAILURES_PER_PASS, POOL_PCT, SEEDS, draw_rows
from src.my_dirs import RESULTS
from src.research.fold_data import load_fold, matrices
from src.research.fold_models import WORKERS
from src.research.reporting import md_table
from src.research.significant import (
    STEP,
    fit_rows,
    lighter,
    matrix,
    noisy_failures,
    pass_rounds,
    random_failures,
    shift_to_rate,
    stop_round,
)
from src.research.version_test import blocks_report, inner_data
from src.splits import load_timeline, rolling_folds

ROUNDS = 7
WEIGHTS = (0.5, 0.25)


@dataclass(frozen=True)
class Plan:
    """How to train: ``hard`` passes in ``rounds`` (0: the draw of the model), ``weight`` of
    ``light``."""

    rounds: int = 0
    hard: bool = False
    weight: float = 1.0
    light: str = "noisy"  # which failures count less: noisy or random

    def control(self) -> "Plan":
        return replace(self, hard=False, light="random" if self.weight < 1 else self.light)


def train(x, y, all_rows, light, plan: Plan) -> list:
    """One model per seed; ``light`` holds the masks of noisy and random failures."""
    weight = lighter(y, light[plan.light], plan.weight) if plan.weight < 1 else np.ones(len(y))
    if plan.rounds:
        return [list(pass_rounds(x, y, all_rows, weight, s, plan.hard, plan.rounds))[-1]
                for s in SEEDS]  # fmt: skip
    n = min(int(y.sum() / FAILURES_PER_PASS), int((y == 0).sum()))
    return [fit_rows(x, y, draw_rows(y, n, s), weight, s) for s in SEEDS]


def average(models, rows) -> np.ndarray:
    return np.mean([m.predict(rows) for m in models], axis=0)


def light_failures(x, y, start) -> dict[str, np.ndarray]:
    noisy = noisy_failures(x, y, start)
    return {"noisy": noisy, "random": random_failures(y, int(noisy.sum()))}


class Inner:
    """The early training parts of a fold to fit on, the late ones to choose on."""

    def __init__(self, k: int):
        d = inner_data(k)
        self.x, self.y = d.x.iloc[d.early].reset_index(drop=True), d.y[d.early]
        self.start, self.late_y = d.start[d.early], d.y[d.late]
        self.late, self.rows = matrix(d.x.iloc[d.late]), matrix(self.x)

    def score(self, models) -> float:
        weight = np.where(self.late_y == 1, 1.0, 100 / POOL_PCT)
        p = average(models, self.late)
        return float(average_precision_score(self.late_y, p, sample_weight=weight))


def first_scores(k: int) -> tuple[dict, dict]:
    """PR-AUC of the model, of every round and of every weight; and the lighter failures of the
    fold."""
    d, out = Inner(k), {}
    for hard in (True, False):
        chains = [pass_rounds(d.x, d.y, d.rows, np.ones(len(d.y)), s, hard, ROUNDS) for s in SEEDS]
        for r, models in enumerate(zip(*chains, strict=True)):
            out[Plan(r + 1, hard)] = d.score(models)
        print(f"fold {k + 1}: {'hard' if hard else 'random'} rounds done", flush=True)
    light = light_failures(d.x, d.y, d.start)
    plans = [Plan(weight=w, light=who) for w in WEIGHTS for who in light]
    for plan in [Plan(), *plans]:
        out[plan] = d.score(train(d.x, d.y, d.rows, light, plan))
    print(f"fold {k + 1}: weights done, {light['noisy'].sum()} noisy failures", flush=True)
    return out, light


def later_scores(k: int, light: dict, plans: list[Plan]) -> dict:
    d = Inner(k)
    return {plan: d.score(train(d.x, d.y, d.rows, light, plan)) for plan in plans}


def block_scores(k: int, plan: Plan) -> pd.DataFrame:
    """Probabilities of the version (p) and its control on evaluation block ``k``."""
    d = load_fold(k)
    a, b = matrices(d)
    tl = load_timeline()
    rate = tl.Response.to_numpy()[rolling_folds(tl)[k].train].mean()
    start = tl.set_index("Id").t_min.loc[d.ids_train].to_numpy()
    light = light_failures(a, d.y_train, start) if plan.weight < 1 else {}
    own, new = matrix(a), matrix(b)
    real = np.where(d.y_train == 1, 1.0, 100 / POOL_PCT)
    out = pd.DataFrame({"Id": np.sort(d.ids_eval), "fold": k + 1, "Response": d.y_eval})
    for name, version in (("p", plan), ("control", plan.control())):
        models = train(a, d.y_train, own, light, version)
        out[name] = shift_to_rate(average(models, new), average(models, own), real, rate)
    return out


def pick(scores: dict[Plan, list[float]]) -> tuple[Plan, Plan]:
    """The best number of rounds and the best weight, by the rule."""
    mean = {p: np.mean(v) for p, v in scores.items()}
    best = stop_round([mean[Plan(r + 1, True)] for r in range(ROUNDS)]) + 1
    return Plan(best, True), max((Plan(weight=w) for w in WEIGHTS), key=mean.get)


def main() -> None:
    with ProcessPoolExecutor(WORKERS) as pool:
        first, light = zip(*pool.map(first_scores, range(4)), strict=True)
        scores = {p: [f[p] for f in first] for p in first[0]}
        hard, weighted = pick(scores)
        both = Plan(hard.rounds, True, weighted.weight)
        plans = [both, both.control()]
        later = list(pool.map(partial(later_scores, plans=plans), range(4), light))
        scores |= {p: [f[p] for f in later] for p in plans}
    versions = {"hard passes": hard, "noisy failures": weighted, "both": both}
    mean = {p: float(np.mean(v)) for p, v in scores.items()}
    allowed = {n: p for n, p in versions.items() if mean[p] > mean[p.control()]}
    best = max({"XGBoost model": Plan(), **allowed}.items(), key=lambda v: mean[v[1]])[0]

    def line(name: str, p: Plan) -> dict:
        return {
            "version": name,
            **{f"fold {i + 1}": f"{v:.4f}" for i, v in enumerate(scores[p])},
            "mean PR-AUC": f"{mean[p]:.4f}",
            "against the XGBoost model": "" if p == Plan() else f"{mean[p] - mean[Plan()]:+.4f}",
        }

    rounds = pd.DataFrame(
        {
            "passes per failure": STEP * r,
            "half of them hard": f"{mean[Plan(r, True)]:.4f}",
            "all random": f"{mean[Plan(r, False)]:.4f}",
            "": "**chosen**" if r == hard.rounds else "",
        }
        for r in range(1, ROUNDS + 1)
    )
    table = [line("XGBoost model", Plan())]
    for name, p in versions.items():
        table += [line(name, p), line(f"control of {name}", p.control())]
    weights = [line(f"{p.light} failures count {p.weight}", p) for p in scores
               if not p.rounds and p.weight < 1]  # fmt: skip
    share = ", ".join(f"{v['noisy'].sum():,}" for v in light)
    text = [
        "# Do significant samples help? (week 7.7, step 3)",
        "",
        "Generated by `scripts/experiments/significant_samples.py`; its docstring holds the "
        "versions and the rule, written before the run. Test split not read.",
        "",
        "## Rounds: mean PR-AUC on the last 15% of the training parts",
        "",
        md_table(rounds),
        "",
        "## Failures that look like noise",
        "",
        f"Found in the four folds: {share}.",
        "",
        md_table(pd.DataFrame(weights)),
        "",
        "## Choosing, on the last 15% of each fold's training parts",
        "",
        md_table(pd.DataFrame(table)),
        "",
        f"Hard passes: {STEP * hard.rounds} passes per failure. Weight of noisy failures: "
        f"{weighted.weight}. Better than their control: {', '.join(allowed) or 'none'}.",
        "",
    ]
    if best == "XGBoost model":
        text += ["**No version that beats its control beats the XGBoost model here, so the "
                 "evaluation blocks were "
                 "not used. The XGBoost model stays.**"]  # fmt: skip
    else:
        with ProcessPoolExecutor(WORKERS) as pool:
            df = pd.concat(pool.map(partial(block_scores, plan=versions[best]), range(4)))
        text += blocks_report(df.reset_index(drop=True), best, "control")
    (RESULTS / "significant_samples.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text[4:]))


if __name__ == "__main__":
    main()

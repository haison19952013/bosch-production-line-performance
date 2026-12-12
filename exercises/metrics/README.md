# Metrics for rare failures: hands-on exercises

Six short exercises on the metrics this project reports. You build each metric from scratch in NumPy, check it against scikit-learn, and then explain it in plain English. The guides give tasks, hints and checks. They do not give solutions.

The project context: about 0.58% of Bosch parts fail the final check. Every exercise uses numbers at that scale.

## Setup

Run everything from the repo root.

```bash
mkdir -p exercises/metrics/work/figures
uv run python -c "import numpy, sklearn, matplotlib; print(numpy.__version__, sklearn.__version__, matplotlib.__version__)"
```

The guides were checked with Python 3.12, numpy 2.5.5, scikit-learn 1.10.0 and matplotlib 3.11.2.

Rules for your code:

- Write your scripts in `exercises/metrics/work/` and run them with `uv run python exercises/metrics/work/<file>.py`.
- Save plots to `exercises/metrics/work/figures/` with `fig.savefig(...)`. Do not rely on `plt.show()`.
- Name scripts so they can be imported (`ex01.py`, not `01.py`). Later exercises reuse earlier functions with `from ex01 import counts`. This works because Python puts the script's folder on the import path.
- Do not import from the repo's `src` package. `src/metrics.py` holds the thin sklearn-based helpers you will compare against at the end of exercise 05.
- Set seeds explicitly. Where a guide gives an expected number, it also gives the seed.

## Shared data generator

Most exercises use the same synthetic scores, so your numbers can match the guides. Put this in `exercises/metrics/work/common.py`:

```python
import numpy as np

def make_scores(n, prevalence, sep, seed):
    """Labels and scores: passes score N(0, 1), failures score N(sep, 1)."""
    rng = np.random.default_rng(seed)
    n_pos = int(round(n * prevalence))
    y = np.zeros(n, dtype=int)
    y[:n_pos] = 1
    score = rng.normal(0, 1, n) + sep * y
    perm = rng.permutation(n)
    return y[perm], score[perm]
```

`sep` is the signal strength: how far failures sit above passes, in standard deviations. The prevalence is exact, so only the scores are random. With `sep=2` the theoretical ROC-AUC is Phi(2 / sqrt(2)), about 0.921.

## Order and time

| File | Topic | Time |
|---|---|---|
| [01_confusion_matrix.md](01_confusion_matrix.md) | Counts, accuracy, precision, recall, specificity, F1 | 1 h |
| [02_mcc.md](02_mcc.md) | Matthews correlation coefficient, threshold sweep | 1.5 h |
| [03_roc_and_pr_curves.md](03_roc_and_pr_curves.md) | ROC, ROC-AUC, PR curve, average precision, ties | 2.5 h |
| [04_prevalence_experiment.md](04_prevalence_experiment.md) | What prevalence does to each metric | 1.5 h |
| [05_alert_rate_and_cost.md](05_alert_rate_and_cost.md) | Alert rate, lift, expected cost, honest thresholds | 2 h |
| [06_calibration_and_noise.md](06_calibration_and_noise.md) | Brier, reliability, downsampling fix, bootstrap | 2 h |

Do them in order. Each one reuses functions from the one before.

## How each file works

- **Goal**: what you will be able to do.
- **Tasks**: numbered. Write code, then run the check.
- **Hints**: hidden in `<details>` blocks. Try first.
- **Check**: a comparison against sklearn or a number range you should land in.
- **Say it in plain English**: write two or three sentences as you would in an interview. Save them in `work/answers.md`. This is the most important part.
- **Common mistakes**: read these after you finish, not before.

## What you will be able to explain afterwards

- Why 99.4% accuracy means nothing when 0.6% of parts fail.
- What precision, recall and false positive rate mean for a line engineer who has to inspect flagged parts.
- Why MCC is 0 for a model that never flags anything, and why it is a fair single number at a chosen threshold.
- What one point on a ROC curve and on a PR curve means: "flag everything above this score".
- Why ROC-AUC barely moves when failures get rarer, while PR-AUC collapses, and why a random model's PR-AUC equals the prevalence.
- Why sklearn's average precision is a step sum and not a trapezoid.
- How to turn a score into a decision: a fixed alert rate or a minimum expected cost, picked on validation and reported on test.
- Why a threshold tuned on the test set flatters the result, and by roughly how much.
- What training on downsampled passes does to predicted probabilities, and the one-line fix.
- How wide a confidence interval is when you only have about 1,000 failures.

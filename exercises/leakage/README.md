# Leakage lab: hands-on exercises

Three exercises for week 6. In each one you build a leak on purpose, measure how much it flatters the score, and remove it. The guides give tasks, hints and checks. They do not give solutions.

All data is synthetic, so you know the truth. In exercise 01 there is nothing to learn at all, and the leaky version still looks good.

## Setup

Run everything from the repo root.

```bash
mkdir -p exercises/leakage/work
```

- Write your scripts in `exercises/leakage/work/` (`ex01.py`, `ex02.py`, `ex03.py`) and run them with `uv run python exercises/leakage/work/ex01.py`.
- Do not import from `src/`.
- Do the exercises before you read sections 2 to 4 of [the validation report](../../docs/validation_report.md). That report shows the same effects on Bosch.

The guides were checked with Python 3.12, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0 and xgboost 3.4.1.

## Order and time

| File | The leak | Time |
|---|---|---|
| [01_selection_leakage.md](01_selection_leakage.md) | Choosing columns on all the data before validating | 1.5 h |
| [02_split_schemes.md](02_split_schemes.md) | Parts of the same batch on both sides of a random split | 1.5 h |
| [03_target_encoding.md](03_target_encoding.md) | A feature built from the label, and how to detect it | 2 h |

## What you will be able to explain afterwards

- How pure noise can score an ROC-AUC of 0.75 in cross-validation.
- When selection leakage is large and when it is too small to see.
- Why a random split can overstate a model when parts share a batch, and how a grouped or time-ordered split fixes it.
- Why leave-one-out target encoding is a trap, and what out-of-fold encoding does instead.
- How to answer "How do you detect data leakage?" with an example you built yourself.

# Bosch production line failure prediction

[![checks](https://github.com/haison19952013/bosch-production-line-performance/actions/workflows/ci.yml/badge.svg)](https://github.com/haison19952013/bosch-production-line-performance/actions/workflows/ci.yml)

Which parts will fail the final quality check on a production line? This project answers that with public Bosch data on 1.18 million parts, of which only **0.58% fail**. It covers the full path from raw files to a tested scoring service, and it puts one question first: **how much of the score is real?**

## The main result

The same problem gives very different scores, depending on how carefully it is measured:

| How it was measured | PR-AUC | Times better than chance |
|---|---|---|
| With leaked information, random split | 0.306 | 49 |
| Without the leak, random split | 0.139 | 22 |
| Without the leak, trained on the past and scored on later parts | 0.112 | 18 |
| **One locked test on the last 20% of the parts** | **0.030** | **7** |

Only the last row says what to expect on new parts. In that test, the model caught 103 of 964 failures (11%), and 12% of its alerts were real failures. With assumed costs of 10 per unnecessary check and 500 per missed failure, using its alerts costs 9% less than checking nothing (95% interval: 6% to 13%).

All 103 failures were on one unusual route through the line. A one-line rule for that route saves almost as much as the model. The [case study](docs/case_study.md) tells this story on one page.

*PR-AUC measures how many flagged parts are real failures, averaged over the ranked list. Guessing scores about the failure rate, which differs between the rows, so compare them by the last column. The first row uses an earlier version of the model.*

## What is in this project

| Topic | What was done | Read more |
|---|---|---|
| **Honest validation** | Time-ordered evaluation, a leak found in the row numbers, and a final test with rules written down before it ran once | [Validation report](docs/validation_report.md), [final test](docs/results/final_test.md) |
| **Modeling** | XGBoost on 767 sparse columns, 18 ways of handling class imbalance, calibrated probabilities, and an alert rule based on costs | [Model card](docs/model_card.md) |
| **Second opinion** | A comparison with NVIDIA's pretrained Kumo Tabular model, which was not a clear win | [Model comparison](docs/model_comparison.md) |
| **Product** | One feature function for files and requests, a FastAPI service, a model registry with rollback, monitoring, and a replay of retraining schedules | [Architecture](docs/architecture.md) |
| **Tests** | 357 automated tests, including checks against leakage and an end-to-end run on made-up data with every push | [CI workflow](.github/workflows/ci.yml) |

I also explain the project step by step in a [series of articles](https://haison19952013.github.io/sonle-site/blog/#bosch).

## Try it without the data

The Kaggle data is too large to include here, so the project can make up its own. These commands need [uv](https://docs.astral.sh/uv/) and a Bash shell (Git Bash on Windows). After installation they take about half a minute.

```bash
git clone https://github.com/haison19952013/bosch-production-line-performance.git
cd bosch-production-line-performance
uv sync

export BOSCH_DATA=data/demo                    # every command below uses this folder
uv run python src/synthetic.py --out data/demo # 25,000 made-up parts with one risky route
uv run python src/build.py --only split,station_counts
uv run python src/manifest.py --write          # checksums of the data files
uv run python src/train.py                     # prints the folder of the new model
```

Training saves a model but doesn't put it into use. Promote it with the version that `train.py` printed, then score the new parts or start the service:

```bash
uv run python src/registry.py promote part_failure_xgb/<version> --reason "first model"

uv run python src/score.py --recent-rate 0.025 --out data/demo/scores.parquet \
    --parts data/demo/parquet/test_numeric.parquet data/demo/parquet/test_categorical.parquet

uv run python src/api.py                       # http://127.0.0.1:8000/docs
```

Scores on made-up data only show that the pipeline works. They say nothing about Bosch.

## Run it on the real data

1. Download the files from the [Kaggle competition](https://www.kaggle.com/c/bosch-production-line-performance/data). Each training table is 2 to 3 GB unpacked.
2. Put each file in a folder with its own name, for example `data/train_numeric.csv/train_numeric.csv`.
3. Open a new shell, so that `BOSCH_DATA` is not set, and run:

```bash
uv run python src/build.py --from-csv   # convert to Parquet, then build the split and the features
uv run python src/manifest.py           # compare your files with the ones used here
uv run python src/train.py
```

Training stops if a data file differs from the saved checksums. If you accept the difference, save your own with `src/manifest.py --write` and add `--allow-dirty` to the training command.

## Where things are

| Folder | Content |
|---|---|
| `src/` | The product: commands to build, train, score, serve and monitor, and the code they share |
| `scripts/experiments/` | One script per experiment. Each writes its own report |
| `docs/` | Reports and write-ups, with an [index](docs/README.md) |
| `tests/` | Automated tests |
| `exercises/` | Learning guides on DuckDB, metrics, XGBoost and leakage |

Every modeling decision and its reason is logged in [PROGRESS.md](PROGRESS.md).

## Limits

- **It has never run in a factory.** The data is public, anonymized and from 2016, so nothing here explains the physical cause of a failure.
- **It is not an early warning.** A part is scored when it reaches the final check, with the measurements from all stations.
- **The costs are assumed.** Bosch published none, so replace them with your own.
- **The test period was not fully unseen.** Early models were scored on it in the first weeks. No choice after 20 December 2026 used it.

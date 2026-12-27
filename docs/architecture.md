# Architecture

How the XGBoost model is trained, saved and used. For engineers who are new to this repository. What the model is worth, and where it fails, is in the [validation report](validation_report.md) and the [error analysis](results/error_analysis.md).

## The whole system

```mermaid
flowchart TD
    raw[(Parquet files of parts)] --> build[src/build.py<br/>split and station counts]
    build --> train[src/train.py]
    config[config.json] --> train
    manifest[data_manifest.json<br/>checksums] --> train
    train --> bundle[(models/part_failure_xgb/version<br/>model, column list, alert rule, metadata)]
    bundle --> registry[src/registry.py<br/>which model is in use]
    registry --> score[src/score.py<br/>files of parts]
    registry --> monitor[src/monitor.py<br/>checks]
    registry --> api[src/api.py<br/>single requests]
    feature{{build_features}} -.same code.-> score
    feature -.same code.-> api
    feature -.parity test.-> train
    score --> out[(scores file)]
    out --> monitor
    results[(known results)] --> monitor
    results --> score
    monitor --> report[report with warnings]
    api --> client[JSON answer]
```

| Piece | What it does |
|---|---|
| `config.json` | All settings of the XGBoost model: training, XGBoost, alert rule |
| [src/build.py](../src/build.py) | Makes the time split and the feature tables from the Parquet files |
| [src/train.py](../src/train.py) | Fits the XGBoost model and saves it as one folder. Stops on uncommitted code or changed data files. The window `all` in the settings uses every labelled part; any other window stops on a part of the test split |
| [src/registry.py](../src/registry.py) | Says which saved model is in use, and goes back to the one before |
| [src/runs.py](../src/runs.py) | Opens the list of all training and fold runs |
| [src/features/featurize.py](../src/features/featurize.py) | `build_features`: raw part to the 767 columns of the XGBoost model. Reads nothing but the part's own row |
| [src/score.py](../src/score.py) | Scores files. Can shift the scores to the recent failure rate |
| [src/monitor.py](../src/monitor.py) | Compares a batch with the training period, and scores with known results |
| [src/api.py](../src/api.py) | Scores up to 1,000 parts per request, with the stations that raised each score |

Training reads saved tables because that is faster. A test compares them with `build_features`, value by value, so training and scoring cannot drift apart unnoticed.

## When a prediction is made

A part is scored **when it has reached the final check**, just before the result is known. The model uses measurements from all stations, so it is not an early warning. It can decide which parts to inspect more closely, not which parts to pull off the line early.

## Files or requests?

| | `src/score.py` | `src/api.py` |
|---|---|---|
| Input | Parquet files | JSON, up to 1,000 parts |
| Alert rule | Shifted to the recent failure rate, then 1.96% (needs 10,000 parts or more, and the rate) | Always the plain 1.96% |
| Reasons per part | No | Top three stations |
| Speed on the development PC | 1.18 million parts in about 20 s | About 0.2 s for 1 part or 100 parts (median) |

The probabilities are identical. **The alerts can differ**, because one request is too small to be shifted. In the tests on past data the shift changed little: 85.9% against 86.5% of the cost of flagging nothing in the worst period ([alert rule](results/operating_point.md)). For the same reason the service has no "top 1%" rule: that needs a whole batch.

## The service

Start it with `uv run python src/api.py`. It loads the model in use (see [Changing the model](#changing-the-model)). Interactive documentation is at `http://127.0.0.1:8000/docs`.

`POST /v1/score` takes only what was measured. A column that is left out counts as "not measured", which the model reads as "this part skipped the station". So send every value that was measured (about 180 for a typical part): without its S24 values, the riskiest part of one test fell from 54.5% to 0.6%. This example is short on purpose:

```json
{"parts": [{"id": 1, "numeric": {"L3_S32_F3850": 0.12}, "categorical": {"L3_S32_F3854": "T2"}}]}
```

The answer has the model version, the rule, and one entry per part in the same order. This is a real answer for one of the riskiest Kaggle parts, with rounded numbers and `received` and `warnings` left out:

```json
{
  "model": "part_failure_xgb/20261227-030411",
  "rule": "probability >= 1.96%, not shifted: no recent failure rate given",
  "parts": [{
    "id": 46591, "probability": 0.545, "alert": true,
    "top_stations": [
      {"station": "L1_S24", "contribution": 5.03},
      {"station": "L3_S29", "contribution": 0.23},
      {"station": "L3_S38", "contribution": 0.14}
    ]
  }]
}
```

`contribution` is in log-odds. It says what the model used, **not what caused a failure**. Only stations that raised the score are listed. `route flag` can appear instead of a station: it marks parts that visit S32 and skip S33.

`received` counts the measurements, codes and stations of the part. Compare it with what was measured: the service cannot know that something was forgotten. `warnings` lists values that were scored but look wrong.

| Problem in a request | Answer |
|---|---|
| Column the model does not know | 422 with its name. Ignoring it would turn a typing mistake into "not measured" |
| Text, `true`, `false`, `null` or an infinite number as a measurement | 422 with the field |
| Same `id` twice, no parts, more than 1,000 parts | 422 with the reason |
| Number far outside the training range (by more than the width of that range) | Scored, with a warning. This happens for 0.055% of the parts in our valid split |
| Code that is rare or new to the model | Scored as missing, the same as in the file scorer, with a warning |

`GET /health` says that the service is up and which model it holds. `GET /v1/model` lists the training period, prevalence, threshold and known columns.

## Monitoring

`src/monitor.py` compares a batch of at least 10,000 parts with a reference that `src/train.py` saves inside the model folder. The limits come from time batches of the training period.

| Check | Warns when | Tested on 40 real batches |
|---|---|---|
| New routes | Many parts visited a set of stations never seen in training | No false warning. Finds the loss of S33 every time |
| Strange numbers | More than 1% of the parts have a number far outside the training range | No false warning. Finds a unit that is wrong by a factor of 10 at S30 every time |
| Unknown codes | More than 1% of the parts have a rare or new code | 2 warnings, both for codes that really were rare or new. Finds a changed code format every time |
| Mean probability, alert rate | Far outside what any training batch showed | No warning, also for the planted faults |
| Real against predicted failures | Clearly 1.5 times too many or too few | Warned in 9 of 38 batches, 8 of them after failures became rare in block 3 |
| Recall in the top 1% | Clearly below 0.14 | Warned in 3 of 38 batches |

The last two need `--results`, a file with `Id`, `Response` and `t_max` of parts whose final check is known, and the score files. `src/score.py --results` takes the same file and calculates the recent failure rate from it.

**What it cannot see:**
- **Lost data of S24, S25, S26, S27, S28, S32 or S38.** Such parts look like normal parts that skipped the station. The program that delivers the data has to check this.
- **A moderate shift in one column.** Column values change so much from batch to batch that a shift of one standard deviation does not stand out. The usual limit (PSI above 0.25) would warn for more than 100 columns in every batch. The report lists the columns that moved most, without a warning.
- **What a burst is about.** Just before most failures of the S24 burst, the monitor warned about rare codes at S24 and S25. That was the right moment, but few of the parts with those codes failed, and with batches cut by start time the warning came in another batch. The check of real against predicted failures rose to 1.37 there, below its limit of 1.5.

Details: [monitoring_check.md](results/monitoring_check.md).

## When to retrain

**At every batch of about 14,200 parts, whatever the monitor says.** `src/train.py` takes about 75 seconds. On past data played in time order:

| Policy | New models | Cost against flagging nothing |
|---|---|---|
| Never | 0 | 84.4% |
| Every 10 batches | 3 | 80.5% |
| **Every batch** | 39 | **75.0%** |
| When the monitor warns | 6 | 75.2% |
| When the monitor warns, and a newer model did better on the last 100 failures | 3 | 79.2% |

- **Most of the gain is one episode**, the S24 burst. After it, all policies that retrain are within 0.4 points of each other (84.6% to 85.0%, never: 87.9%).
- **The warning did well once.** Without that one warning its cost is 79.2%. Retraining at every batch does not depend on being warned in time.
- **Waiting for proof costs more than it saves.** In the replay the proof came one batch later, after the worst batch of the burst. Check a new model for errors before it is used, but do not ask it to win first.
- **It needs results quickly.** With results that arrive later the gain shrinks ([retraining_checks.md](results/retraining_checks.md)).

- **The final test showed no gain.** Retrained or not, the model caught the same 103 failures ([final_test.md](results/final_test.md)). That period had no new pattern that the model could learn. Retraining is cheap, so we keep the advice as protection against the next burst, not as a promised gain.

Nothing in this repository retrains by itself: this is the recommended way to run it. Details: [replay.md](results/replay.md).

## Changing the model

`src/train.py` only saves a model. It is used after it has been promoted:

```
uv run python src/train.py
uv run python src/registry.py list
uv run python src/registry.py promote part_failure_xgb/<version> --reason "new batch" --parts <numeric file> <categorical file>
```

Then restart the service. If the new model causes trouble, go back and restart again:

```
uv run python src/registry.py rollback --reason "too many false alarms"
```

`models/registry.json` holds the model in use, the earlier ones, and a log of every change with its reason and checks. A second rollback goes one model further back, not forward to the bad one.

`promote` scores the given parts with both models and stops when the new one looks broken:

| Check | Stops when |
|---|---|
| Files | A file is missing or was changed, or the model uses features that are not allowed. `--force` does not skip this |
| Code | The model was trained with uncommitted changes, so it cannot be made again |
| Riskiest 1% of the parts | The two models share less than 10% of them. Chance gives 1% |
| Mean probability | It differs by a factor of more than 2.5 |

On 40 past models these checks stopped every model that was broken on purpose (mixed-up rows, swapped labels, wrong probability correction) and no healthy one up to 20 batches newer. After a longer gap they stopped 11 of 190 healthy models, because failures had become rarer. Look at the reason, then use `--force`. Details: [promotion_check.md](results/promotion_check.md).

**The checks do not say which model is better.** That is on purpose: waiting for proof cost more than it saved (see above). A somewhat worse model passes, and the monitor has to notice it later.

## Comparing runs

MLflow keeps a list of runs in the file `mlruns.db` on this computer. `uv run python src/runs.py` opens it at `http://127.0.0.1:5000`.

| List | Added by | Holds |
|---|---|---|
| training | `src/train.py` | Settings, commit, training parts, the saved model |
| rolling folds | [fold_run.py](../scripts/experiments/fold_run.py) | Settings, commit, and the results on the four folds |

For example, `uv run python scripts/experiments/fold_run.py --name "depth 6" --set xgboost.max_depth=6` tries deeper trees. The list is for looking and comparing. **Do not pick a new model just because it is on top:** with many runs on the same folds, the best one is partly luck. Which model is in use is decided in the registry only. MLflow's own reporting to its makers is switched off.

## How it is tested

GitHub runs lint, format and all tests on every push ([ci.yml](../.github/workflows/ci.yml)). The real data is private, so [src/synthetic.py](../src/synthetic.py) makes parts with the same column names and one hidden risky route. The test builds, trains, scores a file, starts the service, and restarts it. The scores of the service must equal those of the file exactly.

## Not covered

- **Not deployed.** The service has no login, no encryption and no limit on request size, and listens on the local computer only.
- **Nothing runs the monitor for you.** It is a command: someone, or a scheduler, has to start it and read the warnings.
- **A new model needs a restart** of the service. The registry is a file on one computer, made for one person at a time.
- **Requests are not stored**, so they cannot be compared with later results.
- **One part, one row.** Features that need other parts, such as copies of the same part, are not possible here and are kept out of the XGBoost model on purpose.

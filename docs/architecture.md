# Architecture

How the working model S is trained, saved and used. For engineers who are new to this repository. What the model is worth, and where it fails, is in the [validation report](validation_report.md) and the [error analysis](results/error_analysis.md).

## The whole system

```mermaid
flowchart TD
    raw[(Parquet files of parts)] --> build[src/build.py<br/>split and station counts]
    build --> train[src/train.py]
    config[config.json] --> train
    manifest[data_manifest.json<br/>checksums] --> train
    train --> bundle[(models/model_s/version<br/>model, column list, alert rule, metadata)]
    bundle --> score[src/score.py<br/>files of parts]
    bundle --> monitor[src/monitor.py<br/>checks]
    bundle --> api[src/api.py<br/>single requests]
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
| `config.json` | All settings of S: training, XGBoost, alert rule |
| [src/build.py](../src/build.py) | Makes the time split and the feature tables from the Parquet files |
| [src/train.py](../src/train.py) | Fits S and saves it as one folder. Stops on uncommitted code, changed data files, or a part of the locked test split |
| [src/features/featurize.py](../src/features/featurize.py) | `build_features`: raw part to the 767 columns of S. Reads nothing but the part's own row |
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

Start it with `uv run python src/api.py --model models/model_s/<version>`. Interactive documentation is at `http://127.0.0.1:8000/docs`.

`POST /v1/score` takes only what was measured. A column that is left out counts as "not measured", which the model reads as "this part skipped the station". So send every value that was measured (about 180 for a typical part): without its S24 values, the riskiest part of one test fell from 54.5% to 0.6%. This example is short on purpose:

```json
{"parts": [{"id": 1, "numeric": {"L3_S32_F3850": 0.12}, "categorical": {"L3_S32_F3854": "T2"}}]}
```

The answer has the model version, the rule, and one entry per part in the same order. This is a real answer for one of the riskiest Kaggle parts, with rounded numbers and `received` and `warnings` left out:

```json
{
  "model": "model_s/20261226-023504",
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

## How it is tested

GitHub runs lint, format and all tests on every push ([ci.yml](../.github/workflows/ci.yml)). The real data is private, so [src/synthetic.py](../src/synthetic.py) makes parts with the same column names and one hidden risky route. The test builds, trains, scores a file, starts the service, and restarts it. The scores of the service must equal those of the file exactly.

## Not covered

- **Not deployed.** The service has no login, no encryption and no limit on request size, and listens on the local computer only.
- **Nothing runs the monitor for you.** It is a command: someone, or a scheduler, has to start it and read the warnings.
- **No registry yet** (week 8d): you choose the model folder by hand, and a new model needs a restart.
- **Requests are not stored**, so they cannot be compared with later results.
- **One part, one row.** Features that need other parts, such as copies of the same part, are not possible here and are kept out of S on purpose.

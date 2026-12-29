# Week 8b review

Use this to check week 8b yourself: what exists, what the numbers are, what you should be able to explain without notes, and what is still open. Plan reference: week 8b in [plan.md](../plan.md). All three subtasks are done.

This week did not try to improve the model. It turned the XGBoost model (called S at the time) from experiment scripts into something you can train, save and run. So most "key numbers" here are checks that nothing changed.

## 1. The "done when" check

| The plan says | Status |
|---|---|
| A fresh clone with the documented commands and the local data trains the model and scores a batch | Done. A new clone gave the same model files, byte for byte, and the same 6,505 alerts. It used the installed packages and the finished data files; `uv sync` and `src/build.py` were not run again in the clone. Since 8c.1, GitHub installs everything from zero on each push and runs the steps on made-up data |
| The parity tests pass | Done, see section 3 |
| The reproducibility test passes | Done. Two training runs gave identical files. This was checked by hand; it is not an automatic test, because it needs the data and two minutes |

## 2. Deliverables

| Subtask | Where | Check |
|---|---|---|
| 8b.1 Shared feature function | [src/features/featurize.py](../../src/features/featurize.py) | Equal to the old tables on every part |
| 8b.2 Train command | [src/train.py](../../src/train.py), [src/model/bundle.py](../../src/model/bundle.py) | Same files on every run |
| 8b.2 Data checksums | [src/manifest.py](../../src/manifest.py), [data_manifest.json](../data/data_manifest.json) | Training stops when a data file changed |
| 8b.3 Batch scorer | [src/score.py](../../src/score.py) | Equal to the experiment scores |
| 8b.3 Input checks | [src/features/parts.py](../../src/features/parts.py) | 10 kinds of bad files are refused in the tests |
| Settings in one file (your request) | [config.json](../../config.json), [src/config.py](../../src/config.py) | |
| `src/` split into groups (your request) | [CLAUDE.md](../../CLAUDE.md), section Layout | [test_layout.py](../../tests/test_layout.py) guards it |
| Interview answer | **Not done. Yours to do.** | Section 5 |

228 tests pass.

## 3. Key numbers

| Check | Parts | Difference |
|---|---|---|
| Station counts, new function against the saved table | 1,183,747 | 0 |
| All 767 columns, new function against the old code | 1,183,748 (Kaggle) | 0 |
| Probabilities of block 4, scorer against the experiment | 141,980 | 0 |
| Alerts of block 4 in its ten batches, with the recent failure rate | 141,980 | 0 (436 alerts in both) |
| PR-AUC of block 4, scorer and experiment | 141,980 | 0 (0.0827 in both) |
| Alerts on the Kaggle parts against the submitted cost-rule file | 1,183,748 | 0 (6,505 in both) |

| Speed on this machine | |
|---|---|
| Train the XGBoost model | about 45 to 65 s |
| Score 1.18 million parts | about 20 s |

**A saved model** is a folder `models/part_failure_xgb/<time>/`: three XGBoost files, `feature_spec.json`, `scoring.json` (probability correction and alert rule) and `metadata.json` (commit, settings, data checksums, library versions). Weeks 8c and 8d added `ranges.json` (value ranges, for warnings) and `reference.json` (what the monitor compares with).

**A scores file** has one row per part: `Id`, `probability`, `alert_probability`, `alert`, `rule` and `model`.

## 4. Be able to explain, without notes

1. **What is training-serving skew?** The model gets different inputs in production than in training, for example because two teams wrote the same feature twice. Scores get worse and nothing crashes.
2. **How do we prevent it?** One function, `build_features`, makes the columns. The list of columns and category values is saved with the model. A test compares its output with the training tables, value by value.
3. **Training reads saved tables, not the function. Is that not skew?** It could become skew. The tables are faster to read, and the parity test fails if they ever differ from the function.
4. **Why save the model as `.ubj` and not with pickle?** Pickle runs code when it is opened and often breaks when library versions change. XGBoost's own format is safe to load and is made to work across versions.
5. **How do you know which data and code made a model?** `metadata.json` holds the commit, the settings and a checksum of every data file. Training refuses uncommitted changes, because then the commit would not describe the code that ran.
6. **What happens when somebody edits a saved model?** Loading compares the checksum of every file and stops.
7. **What does the scorer refuse?** Missing or doubled columns, wrong types, infinite values, repeated or missing Ids, files that hold different parts, and empty files. It writes nothing, and exit code 1 tells a scheduler that the job failed.
8. **Why is an unknown category value not an error?** New codes appear in real production. The model treats them as missing, like rare codes in training. Counting them is a job for monitoring (8d).
9. **Why does the scorer need the recent failure rate?** The alert rule shifts the scores of a batch to that rate, because the failure rate changes over time. Without it, the scorer uses the plain 1.96% rule and says so in the output.
10. **Why is there no shift for fewer than 10,000 parts?** The shift makes the average score of the batch equal the recent rate. For one part, the average is that part, so every part would get the same score.
11. **Why may the product not import from `src/research/`?** Then an old experiment could break production, and nobody could delete an experiment safely.

## 5. To do and record (yours)

- **Run it once yourself:** train a model, score the Kaggle files, then break an input file on purpose and read the message. The commands are in section 8.
- **Interview, aloud, about 2 minutes:** "How do you prevent training-serving skew?" Suggested order: what it is, one example of how it happens, the shared function, the saved column list, the parity test, and what monitoring adds.
- **Theory:** the rules on the first pipeline and on skew in Google's Rules of Machine Learning (linked in week 13 of the plan).
- **Google Sheet:** mark 8b.1 to 8b.3 as done.

## 6. Things that went wrong or surprised us

- The settings file moved twice in one day: from Python constants to TOML, then to `config.json`.
- `train.py` depended indirectly on the week 7 experiment code. It was only noticed in the refactor.
- The assumed costs (10 and 500) were written in two places in `src/`.
- No test covered the imports of the experiment scripts, so a move could have broken them silently.
- The plan was written before the alert rule changed in 8.1. The scorer needed an extra input, the recent failure rate.

## 7. Open items and caveats

- **Somebody must calculate the recent failure rate.** In week 8b you had to pass it with `--recent-rate`. Since 8d.2, `src/score.py --results <file>` calculates it from known results.
- **The limit of 10,000 parts** is a judgement: the rule was tested on batches of about 14,200. The exact limit was not tested.
- **No timestamp check.** The plan wanted `t_max` not before `t_min`. The XGBoost model uses no timestamps, so the scorer does not ask for them.
- **The 702 raw columns** were chosen by fill rate on our train split, not again for each training period.
- **The old experiment scripts were not rerun** after the refactor. Their imports are checked and the moved code is identical.
- **You choose the model folder by hand.** Since 8d.1, `src/registry.py` names the model in use.
- Our test split was not read.

## 8. Rebuild from scratch

```
uv sync
uv run python src/build.py                # skips files that exist
uv run python src/manifest.py             # are these the data files we know?
uv run python src/train.py --window train+valid   # the model of this week; about a minute; prints the folder
uv run python src/score.py --model models/part_failure_xgb/<version> --parts data/parquet/test_numeric.parquet data/parquet/test_categorical.parquet --out data/scores/kaggle.parquet
uv run pytest
```

Without `--window`, training now uses all labelled parts (since 8.3b), and the model gives 6,466 alerts on the Kaggle parts instead of 6,505. Add `--recent-rate 0.0058` (an example value) to the scorer to use the shifted alert rule. `src/build.py` needs the raw CSV files converted first (`--from-csv`).

## 9. Ready for week 8c if

- You can answer section 4 aloud, and the interview answer is recorded.
- You trained and scored once yourself.
- FastAPI, pydantic and uvicorn are added with `uv add fastapi uvicorn`, and `uv add --dev httpx` for the tests. This is only needed for the API (8c.2); the synthetic data and CI (8c.1) can start before it.

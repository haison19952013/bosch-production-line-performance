# Week 8c review

Use this to check week 8c yourself: what exists, what the numbers are, what you should be able to explain without notes, and what is still open. Plan reference: week 8c in [plan.md](../plan.md). All three subtasks are done.

The model did not change this week. It got automatic tests on GitHub and a web service.

## 1. The "done when" check

| The plan says | Status |
|---|---|
| CI is green in under 3 minutes without the real data | Done for 8c.1: the first run took one minute. The version with the service ran on 26 Dec 2026, also in about one minute |
| The API gives the same score as the batch scorer for 200 parts | Done, on 200 real parts and on 200 made-up parts. Difference 0 |
| The service answers `/health` after a restart | Done, tested on every run |

## 2. Deliverables

| Subtask | Where | Check |
|---|---|---|
| 8c.1 Made-up data | [src/synthetic.py](../../src/synthetic.py) | Real numeric column names and fill rates, random values, one planted risky route |
| 8c.1 Checks on every push | [ci.yml](../../.github/workflows/ci.yml) | Lint, format, all tests |
| 8c.1 Whole path as a user runs it | [test_end_to_end.py](../../tests/test_end_to_end.py) | Build, train, score, serve, restart |
| 8c.1 Nothing private in git | [test_repository.py](../../tests/test_repository.py) | Fails on data, model or token files |
| 8c.2 Web service | [src/api.py](../../src/api.py) | [test_api.py](../../tests/test_api.py) |
| 8c.2 Top three stations | [src/model/explain.py](../../src/model/explain.py) | The parts add up to the score |
| 8c.3 Architecture note | [architecture.md](../architecture.md) | |
| Interview answers | **Not done. Yours to do.** | Section 5 |

260 tests pass.

## 3. Key numbers

| Check | Result |
|---|---|
| Service against file scorer, 200 real parts | Difference 0, 52 alerts in both |
| Start of the service with the real model | about 2 s |
| Answer time, 1 part | median 207 ms, 95% within 216 ms |
| Answer time, 100 parts | median 225 ms, 95% within 260 ms |
| Parts of our valid split that would get a warning | 0.055% (12% if the limit were the training range itself) |
| First run on GitHub (before the service) | 1 minute; 233 tests passed, 1 skipped because it needs the real data |

The times were measured on this PC with one client, 100 requests each, and include the reasons.

**Made-up data:** 15,000 parts for training and 10,000 to score. Parts of the planted route fail in 40% of the cases, others in 1%. The test asks that more than 95% of the route parts are flagged and fewer than 10% of the others.

## 4. Be able to explain, without notes

1. **What does your CI run for an ML repo?** Lint, format, unit tests, a check that training and scoring build the same columns, the whole path on made-up data, and a check that no data or model is committed.
2. **Why made-up data?** The repository is public and the data is not ours to share. The names and gaps are real, so the code takes the same paths.
3. **What can this CI not tell you?** Whether the model is good. A green run means that the code works, not that the predictions are useful.
4. **How do you know that the tests can fail?** Two mistakes were planted: rounding in scoring only, and a tracked `.parquet` file. Both were caught.
5. **Why are the GitHub actions pinned to a commit?** A version tag can be moved to other code. A commit cannot.
6. **Batch or online for this model?** Batch fits best: the parts reach the final check in large numbers, and the alert rule needs a large batch. The service is for looking at single parts and for other programs.
7. **Why can the alert differ between file and service?** The file scorer can shift a batch to the recent failure rate. One request is too small for that.
8. **How do you handle bad input?** Refuse with status 422 and the name of the field. An unknown column is refused too, because otherwise a misspelled name silently counts as "not measured".
9. **Why warn about a strange number and not refuse it?** A part with an unusual measurement may be the one worth checking. The model alone would not show it: trees only ask whether a value is above a limit, so 5000 can score the same as 0.12.
10. **What if a measurement is forgotten?** The model reads it as "skipped the station", and the score is wrong without an error. The service returns how much it received, so the sender can compare.
11. **Why is an unknown category value accepted, but an unknown column not?** New codes appear in normal production. A new column name means that the program sending the data is wrong.
12. **What do the top three stations mean?** They raised the score the most. They do not say what caused a failure.
13. **Why does one part take almost as long as 100?** Most of the time is fixed cost per request, such as preparing the 767 columns and calling three models, and not work per part. (Likely; the steps were not timed one by one.)

## 5. To do and record (yours)

- **Try the service:** start it, open `http://127.0.0.1:8000/docs`, send the example, then misspell a column, send 5000 as a measurement, and read the answers.
- **Look at a run:** open the Actions tab on GitHub and read the steps.
- **Interview, aloud, about 2 minutes each:** "What does your CI run for an ML repo?" and "How would you serve this model, and how do you handle bad input?"
- **Theory:** testing without the data, and what a CI pipeline for an ML repository runs.
- **Google Sheet:** mark 8c.1 to 8c.3 as done.

## 6. Things that went wrong or surprised us

- The test that compares training and scoring columns needs data, so GitHub would have skipped it silently. It now runs on the made-up data too.
- Numbers such as `NaN` in a request can break the error message itself, because `NaN` is not valid JSON. The service leaves the input out of its error messages.
- A script called `http.py` broke Python's own `http` module. Files in `src/` are run by path, so the same could happen there. A test now forbids such names.
- Looking up each column name rebuilt a list of 968 names every time. This was found while reading the code and fixed.

## 7. Open items and caveats

- **Not for a network.** The service has no login and no limit on request size. It listens on this computer only.
- **No limit on speed was tested:** one client, no parallel requests.
- **The test tool warns** that `httpx` will be replaced in `starlette`'s test client. It works today.
- **The file scorer does not warn about strange values.** Since 8d.2, `src/monitor.py` counts them for a batch.
- **Models saved before 26 Dec 2026** have no value ranges. The file scorer still uses them, the service asks for a new training run.
- **Results on made-up data say nothing about Bosch.**
- **Monitoring, registry and retraining over time** came in week 8d.
- Our test split was not read.

## 8. Rebuild from scratch

```
uv sync
uv run pytest                                                   # includes the whole path on made-up data
uv run python src/train.py                                      # needs the real data files
uv run python src/api.py --model models/part_failure_xgb/<version>   # then open http://127.0.0.1:8000/docs
```

To play with made-up data, follow the commands at the top of [src/synthetic.py](../../src/synthetic.py).

## 9. Ready for week 8d if

- You can answer section 4 aloud, and both interview answers are recorded.
- You sent one good and one bad request to the service yourself.
- You decided how much of 8d to do. Suggested order: monitoring (8d.2), the replay of retraining over time (8d.3), then tracking and registry (8d.1). The neighbour model in the service (8d.4) was removed from the plan.

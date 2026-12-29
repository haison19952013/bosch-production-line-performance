# Week 1 review

Use this to check week 1 yourself: what exists, what the numbers are, what you should be able to explain without notes, and what is still open. Plan reference: week 1 in [plan.md](../plan.md).

## 1. The "done when" sentence

> The training set has **1,183,747 parts**, **6,879 failures (0.581%)**, and **18.9% of numeric cells are non-null**.

The leakage list needs at least 5 items. It had 10 at the end of week 1; week 6 added risk 11 (record copies).

## 2. Deliverables

| Plan deliverable | Where | Check |
|---|---|---|
| Parquet dataset | `data/parquet/train_numeric.parquet` (219 MB), `train_date.parquet` (837 MB). Built by [convert_to_parquet.py](../../scripts/data/convert_to_parquet.py). Git-ignored. | Row counts match the CSVs |
| Sampling rule | [PROGRESS.md](../../PROGRESS.md) decisions; [make_sample.py](../../scripts/data/make_sample.py); `train_numeric_sample10.parquet` | Can you state the rule and its limit? (section 4, Q5) |
| Data dictionary by line and station | [data_dictionary.md](../data/data_dictionary.md), [data_dictionary.csv](../data/data_dictionary.csv). Built by [build_data_dictionary.py](../../scripts/data/build_data_dictionary.py). | 4,264 features, 52 stations |
| Profiling notebook | [profile_numeric.md](../data/profile_numeric.md), from [profile_numeric.py](../../scripts/data/profile_numeric.py). A script and report instead of a notebook, by choice. | |
| Leakage-risk list | [leakage_risks.md](../data/leakage_risks.md) | 10 risks with guards and status |
| Interview recording | **Not done. Yours to do.** | Section 5 |

Also written: [data_description.md](../data/data_description.md) (challenge and files), and [check_date.py](../../scripts/data/check_date.py) (timestamp summary and two checks).

## 3. Key numbers

| Fact | Value | Source |
|---|---|---|
| Training parts | 1,183,747, all `Id` unique | profile |
| Failures | 6,879 (0.581%) | profile |
| Features | 968 numeric, 2,140 categorical, 1,156 date | dictionary |
| Lines and stations | 4 lines, 52 stations (50 in the numeric file) | dictionary |
| Numeric cells non-null | 18.92% (categorical 2.7%, date 17.8%) | profile, dictionary |
| Measurements per part | mean 183, median 190, range 0 to 327 | profile |
| Numeric columns under 1% filled | 227 of 968 | profile |
| Categorical columns completely empty | 163 of 2,140 | dictionary |
| Parts with no numeric and no timestamp | 582 (0.05%) | check_date |
| Median time on the line, all parts | 3.70 timestamp units (4.49 for train and valid only, the number used from week 6 on) | check_date |
| Working dataset | 124,213 rows: 6,879 failures + 117,334 passes (9.97%); failure rate 5.54% | make_sample |
| Accuracy of predicting "pass" for all | about 99.4% | 1 - 0.581% |

## 4. Be able to explain, without notes

1. **Why is accuracy a bad metric here?** Predicting all passes scores 99.4% and catches no failure. PR-AUC, MCC and recall at an alert rate describe rare-event performance. Always state prevalence.
2. **What do `L3_S36_F3939` and `L3_S36_D3940` mean?** Line 3, station 36, feature 3939 (a value); the D column is a timestamp. A date column is usually the time of the feature numbered one less. This holds for 1,124 of 1,156 date columns, not all. The numbers are only IDs.
3. **Why is most of the data empty?** A part visits only some stations, so cells for the others are empty. Missingness describes the route and is informative. A timestamp exists exactly when its measurement does (366 of 366 pairs).
4. **What are the date values?** Timestamps on an anonymized scale, 0 to about 1,716 in this data. The paper estimates 0.01 is about 6 minutes, so a week is about 16.75 units. That is an estimate, not documented.
5. **How was the working dataset built and what is it good for?** Keep every failure and a passed part if `hash(Id + 20261210) % 100 < 10`. It is for fast iteration only. Its failure rate is 5.54%, so probabilities are inflated and scores on it are not valid. Scores come from the full unsampled holdout.
6. **Why does `Id` matter?** `Id` is not in production order (Spearman 0.002 with the first timestamp). Do not use it as a feature or split by it. Define time from timestamps.
7. **Give 4 leakage risks and a guard for each.** Columns chosen on all the data (select inside train); sampling before the split (score on the full holdout); time mixed across the split (time-ordered split); preprocessing fitted on all data (fit on train only). Also: features from neighbouring parts, station features that exist because of the failure, threshold and hyperparameters tuned on test.
8. **Why DuckDB and Parquet?** The CSV is 2 to 3 GB and about 9 GB as floats in pandas. DuckDB streams it, and Parquet with zstd made the files about 10 times (numeric) and 3.5 times (date) smaller and reads only the needed columns.

## 5. Interview prompt to record

"You have 1.2 million rows and 0.6% positives. What would you do?" Record about 3 minutes and listen back. Check against the plan's frame:

clarify the goal and the cost of errors; check data and labels; baseline; metric; validation; improve; deploy; monitor.

Note which steps you skipped. Anchors you can use from this week: the all-pass accuracy of 99.4%, a time-ordered split because neighbouring parts share information, and evaluating on unsampled data.

## 6. Corrections found in outside sources

Worth knowing so you do not repeat them:

- The NYC blog says about 5% of numeric, 1% of categorical and 7% of date cells are populated. The data says 18.9%, 2.7% and 17.8%.
- The arXiv paper says 1,184,687 training parts. The file has 1,183,747.
- Sources give 51 or 52 stations and between about 4,700 and 7,150 routes. We found 52 stations in the date file. Week 5 counted 7,927 distinct routes in the date file.
- The pairing rule `D(n)` = time of `F(n-1)` has 32 exceptions.

## 7. Open items and caveats

- The interview recording (section 5).
- Plan materials not ticked yet: scikit-learn precision/recall and `matthews_corrcoef` docs, the Kaggle data page (read through your pasted text), the arXiv paper and the NYC blog (summarised, not read in full), the Scania fallback (not needed).
- Not checked in week 1: the number of distinct routes (done in week 5) and the failure rates of stations 32 and 31 (done in week 3, training split only: 5.94% and 0.27%, [route_analysis.md](../results/route_analysis.md)). The failure rate by line, where sources disagree, is still open.
- No `src` code or tests yet beyond [my_dirs.py](../../src/my_dirs.py). Tests start when feature code exists.
- Time logged in the Google Sheet is yours to update. This repo does not track hours.

## 8. Rebuild from scratch

```
uv sync
uv run python scripts/data/convert_to_parquet.py train_numeric train_date
uv run python scripts/data/profile_numeric.py
uv run python scripts/data/make_sample.py
uv run python scripts/data/check_date.py
uv run python scripts/data/build_data_dictionary.py   # about 2 minutes (reads the categorical CSV)
```

## 9. Ready for week 2 if

- You can answer section 4 aloud.
- The recording is done and you know which steps you skipped.
- You are comfortable that all week 2 scores will use the full holdout with a time-ordered split, and that the date summary file gives the time for it.

## 10. Mock interview results (10-11 Dec 2026)

AI interviewer, typed answers. Ratings 1 to 5, pass mark 4. "First" is the first try, "Final" is after hints. The session stopped before the full set of questions.

| Question | First | Final |
|---|---|---|
| Q1: 1.2 million rows, 0.6% positives (full answer) | 2 | 3 |
| Q2: report scores on the 10% sampled data? | 3 | 4 |
| Q2 follow-up: why precision drops, and the rule | 3 | 4 |
| Q3: why are most cells empty? | 3 | 4 |
| Q4: is 99.4% accuracy good? | 4 | 4 |
| Q1 step: goal and cost of errors | did not know | 4 |
| Q1 step: data and label checks | 2 | 2 (not retried in own words) |
| Q1 step: metric | did not know | 4 |
| Q1 step: monitoring | 3 | 4 |
| Q1 step: baseline | 3 | 3 |

### 3 weakest topics and what to reread

| Topic | Gap | Reread |
|---|---|---|
| Baselines | Named no-learning rivals, not a simple learned model (for example logistic regression on per-station summaries) | [plan.md](../plan.md), week 2, "Project" |
| Data and label checks | How `Response` is decided, label count (6,879, 0.581%), rows with no data | [data_description.md](../data/data_description.md), [profile_numeric.md](../data/profile_numeric.md) |
| Validation by time | The last full answer did not mention a time-ordered split | [leakage_risks.md](../data/leakage_risks.md), risk 3 |

### Frame steps I tend to skip

The first answer covered only sampling. By the end the weak steps were **baseline**, **improve** (not covered yet), and the detail in **validation** (all unsampled data, later in time) and **deploy** (how often parts are scored).

### Not tested yet

- File and feature naming (L, S, F, D).
- What the date values are.
- Why `Id` must not be used.
- Leakage: only 1 of at least 3 questions done (sampling before the split).

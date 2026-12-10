# Challenge and data description

**Sources.** This page combines:
- **[K]** the official Kaggle competition Description, Evaluation and Dataset Description text, pasted by the user (the pages themselves are JavaScript-rendered and could not be fetched);
- **[V]** verified against the local files in `data/` (headers and the profile in [profile_numeric.md](profile_numeric.md));
- **[P]** the arXiv paper "Using Big Data to Enhance the Bosch Production Line Performance: A Kaggle Challenge" (https://arxiv.org/html/1701.00705);
- **[B]** the NYC Data Science Academy blog post (https://nycdatascience.com/blog/student-works/15212/).

Re-check anything marked P or B against the Kaggle page before quoting it in a CV or interview.

## The challenge

Kaggle competition "Bosch Production Line Performance" (2016). Bosch records data at every step along its assembly lines, and the competition asks Kagglers to "predict internal failures using thousands of measurements and tests made for each component along the assembly line", so Bosch can deliver quality products at lower cost **[K]**. The data is described as one of the largest by feature count ever hosted on Kaggle, with a highly imbalanced ground truth **[K]**. Failures are about 0.58% of training parts **[V]**.

- **Target:** `Response` (1 = the part fails quality control). Only in the training numeric file **[K][V]**.
- **Metric:** Matthews correlation coefficient (MCC) between predicted and observed `Response` **[K]**. MCC is computed from TP, TN, FP and FN, so it needs hard 0/1 predictions: choosing the threshold is part of the task.
- **Submission:** a CSV with a header and one binary prediction per test `Id`, in the form `Id,Response` **[K]**. Not a probability.
- **Prizes [K]:** $15,000, $10,000 and $5,000 for places 1 to 3.
- **Naive baseline:** predict "pass" for every part. That gives about 99.4% accuracy and MCC 0.
- **Reference scores [P]:** an MCC of 0.215 without time features and 0.407 with them on the public leaderboard in the paper. This shows how much timing information mattered.

## Files

All files are in `data/<name>.csv/<name>.csv` **[V]**. Each part has a unique `Id`, the first column of every file **[K][V]**. The files are split by feature type because of the dataset's size **[K]**.

| File | Columns [V] | Content |
|---|---|---|
| `train_numeric` | 970 | `Id`, 968 numeric measurements, `Response` |
| `train_categorical` | 2,141 | `Id`, 2,140 anonymized categorical features (strings), 34 stations |
| `train_date` | 1,157 | `Id`, 1,156 timestamps, 52 stations |
| `test_numeric` / `test_categorical` / `test_date` | 969 / not checked / not checked | Same columns as train, without `Response` (numeric checked) |
| `sample_submission` | 2 | `Id`, `Response` |

Sizes: each training table is about 2.1 to 2.9 GB uncompressed **[V]**, and mostly empty. Train has 1,183,747 parts **[V]**. (The paper says 1,184,687, which does not match the file.)

## Feature names

`L{line}_S{station}_F{feature}` for numeric and categorical, `L{line}_S{station}_D{feature}` for dates **[K][V]**. Kaggle's example: `L3_S36_F3939` is feature 3939 measured on line 3, station 36 **[K]**.

- **Line:** one of 4 production lines (0 to 3) **[V]**. Station counts in the numeric file: line 0 has 24, line 1 has 2, line 2 has 3, line 3 has 21 **[V]**. The date file also has 2 extra stations on line 3 (23 in total, 52 overall) **[V]**. Sources disagree on the total (51 [P], 52 [B]).
- **Station:** a workstation on a line. Stations are numbered globally (0 to 51), not per line.
- **Feature number:** an anonymized measurement or test at that station. Numbers are not contiguous.
- **Numeric and date columns pair up.** "Each date column ends in a number that corresponds to the previous feature number": `L0_S0_D1` is the time at which `L0_S0_F0` was taken **[K]**. Confirmed in the headers **[V]**. The numeric file uses even feature numbers at station 0 and the date file uses odd ones **[V]**.
- A feature name tells you where in the line a measurement was taken, not what it measures.

## Missing values mean "did not visit"

Parts take different routes through the line, so most cells are empty because the part never reached that station **[B]**, not because a sensor failed. This matters for features: "was measured at all" is informative, which is why the plan builds counts of non-null measurements and the path code.

- Numeric file: 18.92% of cells are non-null, 227 of 968 columns are filled in under 1% of parts, and a part has 183 measurements on average **[V]**. (The blog's "about 5% populated" for numeric does not match the data.)
- Categorical: 2.7% of cells populated on average per feature, with 163 of 2,140 columns completely empty in train and 1,827 under 1% **[V]**. Date: 17.8% populated, 286 of 1,156 columns under 1% **[V]**. (The blog's "about 1% and about 7%" does not match the data either.)
- Each numeric column has exactly the same fill rate as its paired date column, in all 366 pairs **[V]**: a timestamp exists exactly when the measurement does.
- About 4,700 to 7,150 distinct routes through the line; the sources differ **[B][P]**. Not yet checked.

## Dates

The date features give a timestamp for when each measurement was taken **[K]**. Kaggle does not state the unit; values are on an anonymized scale, not calendar dates.

- **Range and unit [P]:** 0 to about 1718, in steps of 0.01. The authors estimate 0.01 is about 6 minutes, so 1 week is about 16.75 units and the data spans about 102 weeks. This is an estimate, not documented.
- **Per part [B]:** most non-null timestamps in a row take only about three distinct values, so a part's time on the line (max minus min) is a compact feature. The paper finds this time difference to be among the most important features **[P]**.
- **Why it matters:** the dates give a production order, which is what the time-ordered split needs. `Id` does **not** follow production order **[V]**: Spearman correlation between `Id` and a part's first timestamp is 0.002, and the mean first timestamp is about 840 to 857 in every Id decile. Define time from the timestamps, never from `Id`.
- **Time on the line [V]:** the gap between a part's first and last timestamp has a median of 3.70 units. First timestamps run from 0.00 to 1716.54.
- **Parts with no data [V]:** 582 parts (0.05%) have no numeric measurement and no timestamp at all. Two of them fail (0.34%).

## Things the sources suggest to check

- Station 32 reportedly has very few parts and a failure rate of about 4.7% against about 0.6% elsewhere, possibly a reprocessing step **[P]**. Station 31 reportedly has the lowest rate, 0.27% **[P]**. Verify on the date and numeric files.
- Failure rates by line: the blog reports rates above 0.6% concentrated in lines 0 and 1 **[B]**; the paper reports no unusual line **[P]**. Verify.
- Weekly periodicity in how many parts are recorded **[P]**, which suggests day-of-week features and shows why neighbouring parts share information.
- Products may form families by route **[P]**. Separate models per family were suggested but not tried.

## Honest limits

- Anonymized features: no physical reasoning, so do not claim causes.
- Competition data from 2016, worked on by many people. Rigor of validation is the differentiator.
- The test set has no labels locally. All reported scores come from a time-ordered holdout of the training data, not the leaderboard.

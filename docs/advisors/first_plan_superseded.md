# Project 1 revision: from "honest but weak" to the best honest model (plan weeks 6 to 8)

> **Superseded.** First Opus plan, 2026-12-20. Its main claim (that the close-`Id` neighbour feature is available at prediction time) was refuted by the advisor probes in [model.md](model.md), and it cut the categorical file, which later probes showed to be useful. Kept only as history; see [../roadmap.md](../roadmap.md).

Planner's proposal, 2026-12-20. Nothing in the repo was edited. Two read-only probe scripts were
run from the scratchpad (`probe_neighbours.py`, `probe_neighbours2.py`, same folder as this file).
They read train and valid labels only. Test labels were not read.

---

## 0. The finding that changes the plan (read this first)

Every feature built so far describes **one part on its own**. The well-known strong signal in
Bosch comes from **how parts relate to the parts around them in time**, and none of that has been
tried. I checked the best-known one (Faron's "magic" Id features from the competition) on our
time split.

Method: sort all labelled parts by `(t_min, Id)`. `next_close` means the next part in that
order has an Id at most 3 higher. No labels are used to build it.

| split | group | parts | failures | failure rate | share of the split's failures |
|---|---|---|---|---|---|
| train | next_close | 27,092 | 2,164 | 7.99% | 41.7% |
| train | other | 682,814 | 3,021 | 0.44% | 58.3% |
| valid | next_close | 5,167 | 311 | **6.02%** | **42.7%** |
| valid | other | 231,476 | 417 | 0.18% | 57.3% |

- In every `next_close` case the next part has the **same `t_min`**. So the neighbour had
  already started before this part's final check, and the feature can be known at prediction
  time, provided `Id` is known then (see the legitimacy questions below).
- The previous-neighbour version carries almost nothing (prev_close only: 0.73%). The signal is
  asymmetric: in a close-Id pair that starts together, the part with the **lower** Id fails.
- It overlaps only partly with the route flag. On train: route and next_close 80.8% (490 parts),
  route only 9.8%, next_close only 6.6%, neither 0.39%.
- A rough valid-only check of the rule "flag if next_close": alert rate 2.2%, recall 42.7%,
  precision 6.0%. Cost is about 71% of flagging nothing (48,560 for false alarms plus 208,500 for
  misses, against 364,000). The best model so far reaches 84% to 85% on valid. This is
  descriptive, a single rule, and the rule was not tuned on valid.
- The neighbour structure is incomplete. The unlabelled Kaggle `test_*.csv` files (already on
  disk, 1.18 M parts, no download needed) hold the other half of the Ids, interleaved in time. At
  prediction time those parts exist too, so the neighbour features should be built over
  train and Kaggle-test parts together. That is legitimate because it uses no labels.

**Legitimacy is the open question, and it is a good interview story either way.** The feature is
only usable if (a) the part's `Id` (serial) is assigned when the part enters the line and is known
at the final check, and (b) Ids do not encode the outcome. Case (b) would apply if, for example,
a failed part were re-registered under a new Id, or if the export sorted Ids by result. Both
cases are leakage risk 6 in a new form. We cannot settle this from anonymized data. We can do
three things: test it (E1b), state it as an assumption, and **ship two models**: a strictly safe
part-only model, and a model with neighbour features that is valid under the stated assumption.

I believe the top Kaggle private-leaderboard MCC was about 0.50 to 0.52, and that these Id and
time-neighbour features were a large part of it. That is from memory and unverified. It was also
measured on Kaggle's split, which is interleaved in time, not ordered by time.

### Facts in the brief that the repo contradicts or refines

1. **Test has been read more than twice.** Test PR-AUC, MCC and cost appear in
   `baselines.md` (week 2), `week3_station_features.md`, `week3_date_features.md`,
   `combined_model.md`, `bootstrap_intervals.md` and `calibration_thresholds.md`. Week 3
   conclusions in PROGRESS.md (for example, summaries "add nothing", lines 34 to 36) cite test
   numbers. So test was used, mildly, for feature-family decisions. The protocol in section 2
   treats it accordingly.
2. Default XGBoost is not just "untuned". It runs 100 trees at learning rate 0.3 with **no early
   stopping**, and `min_child_weight` is in hessian units, so its effective strength changes with
   the pass share and with `scale_pos_weight`. The "more passes score lower" puzzle is very
   likely an artefact of this, not evidence that data hurts (E3 tests it).
3. Everything else in the brief matches the repo: the counts, the route rates, the ablation and
   the 0.0273 vs 0.0408 result.

---

## 1. What to add, cut, merge and reorder

| Idea | Verdict | Reason |
|---|---|---|
| (b) Neighbour-in-time features without labels | **Add, first and biggest** | The probe shows about 40% of failures in a group with a 6% to 8% rate on both train and valid. Nothing else comes close. |
| (b) Delayed-label features | Add, conditional (E5) | Legitimate with a strict cut-off, but expected gain is small at a 0.6% base rate, and the leakage risk is high. Run only after E1 to E3. |
| (f) Rolling-origin folds over train and valid | **Add, early (E2)** | Model selection needs more than 728 failures and must stop touching test. About 4 folds pool about 2,500 to 3,000 evaluation failures and show drift between periods. |
| (a) Learning curve with early stopping and regularisation | **Add (E3)** | Cheap. It resolves the "more data is worse" puzzle, which otherwise blocks every later choice (sample share, tuning ranges). |
| (e) Optuna on rolling folds | Keep (week 8), narrower | Do it after the features are fixed. Use a small space and early stopping. Expected gain is modest next to E1. |
| (d) LightGBM | Merge into E6 as one comparison | Same model family. One run with matched settings on the folds; keep it only if it wins on the pooled folds. |
| (g) Final model on train and valid | **Add (E8)** | 33% more data and 728 more failures, and closer in time to test. Needs a threshold rule that does not depend on valid (section 3). |
| (i) Drift | Add, small (E7) | Recency weighting and the training-window length, tested on folds. Prefer an alert-rate operating point, which is robust to base-rate shift. |
| (j) Two-stage or station model | **Cut as a model**, keep as a report slice | Trees already split on the flag first. Report "outside the route" and "outside route and next_close" slices in error analysis instead. |
| (h) Oversampling (SMOTE) | **Cut** | Weights and downsampling already cover it; SMOTE on 700 mostly empty columns is meaningless and expensive. The theory stays in the user's practice item. |
| (c) Categorical file | **Cut for Project 1**; optional after week 8 | Converting a 2.7 GB CSV costs a lot. I recall (unverified) that it added little on Kaggle. It is not where the remaining signal is. |
| Week 6 split comparison (random, stratified, time) | Keep, now much more interesting | With neighbour features, a random split puts pair members on both sides, so inflation should be large and measurable. |
| Week 6 selection-leakage demonstration | Keep | Cheap. Use the neighbour's *label* with no cut-off as the "deliberately leaked feature". It is realistic and teaches the delayed-label cut-off. |
| Week 7 importance and stability | Keep, run on rolling folds | Reuse the E2 folds. The station-level note must say that neighbour features are not station effects. |
| Week 8 final evaluation, error analysis, model card, case study | Keep | Final evaluation follows the section 2 protocol. |
| Kumo (plan section 10) | Unchanged, after week 8 | Not affected. |

---

## 2. Test discipline protocol

Current state: test (last 20% by time, 964 failures) has been looked at in six reports, and week 3
feature-family conclusions cited it. No model has been chosen *only* by test. It can no longer
claim to be an untouched holdout. The repo has no fresher labelled data. All 1.18 M labelled
parts are in train, valid or test, and the Kaggle test file has no labels.

Rules from now on:

1. **Label test "viewed"** in PROGRESS.md and in the model card: "used for reporting earlier
   models in weeks 2 to 4, and cited in week 3 feature decisions; not used for any choice made
   after 2026-12-20." Being honest about this costs nothing and is good interview material.
2. **All selection happens on rolling-origin folds inside train and valid** (E2). This covers
   features, hyperparameters, pass share, recency weighting, threshold rule and model family.
   Test parts are excluded from these runs. Add a guard in `src/splits.py` that raises if a test
   `Id` reaches a fitting or selection function. It needs a test.
3. **Pre-register before the final run.** Write `docs/final_evaluation_protocol.md` and commit it
   before running the evaluation. It records: the code commit hash, the feature list, the
   hyperparameters, the training data (train and valid, sampling share, weights), the number of
   trees, the calibration (odds formula), the operating rules (section 3), the metrics, and the
   bootstrap method.
4. **Run the final evaluation once.** `scripts/experiments/final_test.py` writes
   `docs/results/final_test.md` and refuses to run if that file exists (a lock). If a bug is found
   afterwards, fix it, rerun once, and report **both** runs, explaining why.
5. **Report two numbers side by side**: the pooled rolling-fold estimate (the selection estimate,
   with bootstrap interval and fold spread) and the one-shot test number (the confirmation). If
   they disagree, report the disagreement; do not re-tune.
6. **Purge gap.** Between training data and any evaluation block, drop parts whose `t_min` lies
   within one 99th-percentile part duration of the boundary. Also check that a same-`t_min`
   group never straddles a boundary. It cannot under the current tie rule, but add a test.
   Neighbour features for evaluation parts may use training parts as neighbours, because those
   are in the past.
7. **Bootstrap**: keep resampling by part, and add a **block bootstrap by time** (for example 20
   time blocks), because the drift is between periods. Report the wider of the two intervals.
8. **Optional external check (unsure it is available).** A Kaggle late submission on the
   unlabelled Kaggle test returns the private-leaderboard MCC. The upload is small (about 11 MB,
   compressible). Two problems: it needs the user's Kaggle account, and that split is interleaved
   in time. So it is comparable with the leaderboard, not with our time-ordered numbers. It is
   never used for choices. The user decides whether to do it.

---

## 3. What "working model" means here, and when to stop

### The deliverable

- **Two scored models**, both built by one command:
  - **Model S (safe)**: part-only features (route flag, counts, kept raw columns). It needs no
    assumption about Ids or other parts.
  - **Model N (neighbour)**: Model S features plus label-free neighbour features (and the
    delayed-label features if E5 passes). It is valid only under the stated assumptions: the
    serial is known at the final check, and only parts started before the prediction moment are
    used.
- **Artefacts**: the saved booster(s), the feature-build steps added to `src.build`, and a
  `score` entry point. Given parts with numeric and date rows, plus the start times and Ids of
  parts already started, it writes the calibrated probability and the flag per part. It also
  needs a short test showing that scoring a part never reads a part that starts later.
- **Prediction moment**: the part has reached the final check. That is when its own last
  timestamp exists. It is **not** an early warning at an earlier station, so say so.
- **Decision rule (primary)**: flag when the corrected probability is at least 10/510 = 1.96%,
  the cost-optimal rule at 10 and 500, using the odds formula already in `src/calibration.py`. It
  needs no threshold fitted on valid, which is what makes it compatible with training on train and
  valid. **Secondary**: a fixed alert budget (flag the top 1% and the top 3% of parts per period).
  It is robust when the failure rate drifts, and it is what an inspection team can staff for.
- **The cost story**: cost relative to flagging nothing, and recall and precision at the operating
  point, with a sensitivity table at cost ratios 1:20, 1:50 and 1:100, because Scania's costs are
  borrowed.

### What the model card must state

Prevalence per period. The prediction moment and the assumptions about Id and neighbours. That
test was viewed earlier (section 2). Both models with intervals (part bootstrap and time-block
bootstrap). Fold-to-fold spread. Calibration (reliability plot, Brier against the base rate).
Performance on the slices: route, next_close, neither. That the route and neighbour signals cover
specific groups and the "neither" group stays near random. No physical causes (features are
anonymized). The data is 2016 Kaggle data. Not deployed.

### Stopping criteria (decide in advance)

- **Features**: stop adding feature families when two consecutive candidates fail the decision
  rule (section 4), or when the E9 deadline arrives.
- **Tuning**: stop when 30 trials without improvement exceed the pooled-fold standard error, or
  after 60 trials or 2 hours of compute, whichever comes first.
- **Ceiling reached**: conclude the honest ceiling is reached when the fold-to-fold spread of
  pooled PR-AUC (or recall at 1%) is larger than the improvement of every remaining candidate, and
  the "neither" slice stays below 2 times random.
- **Honest expectation (unsure)**: if neighbour features hold up, a time-ordered MCC of about
  0.2 to 0.35 and cost of about 60% to 75% of flagging nothing look plausible, against 0.08 and
  93% now. If E1b shows the Id signal is an artefact of the outcome, Model S is the honest model.
  Its ceiling is probably near what we have (MCC about 0.1). The most useful deliverable is then
  the validation report itself: the safe model, the inflation measured under each split, and a
  documented "this signal would be leakage" finding. That is a stronger interview piece than a
  high score.

---

## 4. Ordered experiments

The effort figures are project hours. The plan has about 4.5 project hours per week in weeks 6 to 8
(13.5 h). The user is about 3.5 weeks ahead of the plan's dates (week 6 starts 2027-01-14), so
there is slack before then. I do not know how many hours the user wants to spend in that gap.
**Must-do** items total about 22 h. **If time** items total about 13 h.

Shared decision rule for "keep X": on the rolling folds (E2), pooled PR-AUC of the paired
difference has a 95% bootstrap interval above 0, and recall at a 1% alert rate does not fall in
more than one of the folds. Three seeds with subsampling on, as in the ablation.

### E1. Label-free neighbour features (must, about 5 h; plan week 6 project)

- **Question**: do features describing a part's time-neighbours add signal beyond Model S, on
  time-ordered evaluation?
- **Setup**:
  1. Build a `t_min`/`t_max`/`n_dates` summary for the Kaggle test parts from
     `data/test_date.csv` (local, no labels). Reuse the `train_date` path; mind the 900-term DuckDB
     crash and use pyarrow batches. About 30 to 60 minutes of compute.
  2. Build the union "all parts" table (Id, t_min, t_max, labelled yes/no).
  3. Features per part, with the **cut-off: a neighbour is used only if its `t_min` is at most this
     part's `t_max`**; otherwise NaN:
     - Id gap to the previous and next part in `(t_min, Id)` order;
     - size of the same-`t_min` group and the part's rank in it by Id;
     - time gap to the previous and next part start;
     - the same gaps in `(t_max, Id)` order, with the same cut-off rule.
  4. Model S features plus neighbour features, the E3 training regime if it is ready (otherwise the
     current working setup).
  5. Evaluate on valid first (one view), then on the E2 folds once they exist.
- **Controls (leakage guards)**:
  - Rebuild with **Ids shuffled inside each `t_min` group**. The signal should vanish if it is an Id
    effect. If it does not vanish, the effect comes from group size or timing.
  - Build without the Kaggle test parts, to measure how sensitive the features are to an
    incomplete population.
  - Add a unit test with a fixture: a part's features must not change when parts that start later
    than its `t_max` are added.
- **Leakage risk**: high (time) and unknown (Id semantics). See E1b.
- **What would change the plan**: if the shuffled-Id control keeps the signal, the story is
  timing or group size, not Id, which is safer. If no gain appears on the folds, the probe
  numbers were concentrated in a few periods; check this per fold before giving up.

### E1b. Pair anatomy: legitimacy check (must, about 1.5 h)

- **Question**: are close-Id pairs that start together two physical parts, or one part
  re-registered? Does the higher-Id partner look like a consequence of the lower one failing?
- **Setup**, train only: for pairs, compare paths (`path_code`), count measurements in common,
  compare `t_max` (does the partner finish later than the failing part's final timestamp?), check
  whether the numeric values are identical, and check the partner's failure rate.
- **Decision**:
  - If the partner systematically finishes after the failed part, or repeats its stations, treat
    the Id signal as **likely outcome-driven**: Model N becomes a demonstration only, Model S is
    the working model, and the finding goes into the leakage report.
  - Otherwise, keep Model N with the stated assumption.
- Record the result as risk 11 in `docs/data/leakage_risks.md`.

### E2. Rolling-origin folds (must, about 2 h; feeds every later step)

- **Setup**: add `rolling_folds()` in `src/splits.py` with tests. Over train and valid (about
  946 k parts, 5,913 failures), with origins at the 40%, 55%, 70% and 85% quantiles of `t_min`
  within train and valid. Fold k trains on everything before origin k and evaluates on the next
  15% block, after the purge gap (section 2, rule 6). That gives about 4 blocks of about 140 k
  parts and about 500 to 900 failures each. Evaluation blocks are unsampled. Training uses the
  sampling rule.
- Rescore the current working model and Model S on the folds. That is the new **baseline** table,
  pooled across blocks plus per block.
- **Leakage risk**: low if the purge gap and the group test are in place.
- **What would change the plan**: if the fold-to-fold spread is huge (for example the PR-AUC
  ratio between blocks is above 3), report the per-period recall at an alert rate as the main
  number and use rank-based metrics for selection.

### E3. Training regime and learning curve (must, about 3 h)

- **Question**: with sane settings, does using more passes help? This decides the pass share for
  everything after.
- **Setup**: XGBoost `hist`, learning rate 0.05, up to 3,000 trees, early stopping (100 rounds)
  on an **inner** later-in-time 10% of each fold's training part (never the evaluation block).
  Grid: `max_depth` in {3, 5}; `min_child_weight` in {1, 10, 50}, scaled by the weighted
  positive count; pass share in {10%, 30%, 100%}; `scale_pos_weight` = the full ratio. Features:
  Model S, plus E1 features if they are kept. Run on 2 folds to stay cheap.
- **Decision**: pick the smallest pass share within one standard error of the best. Write down why
  the default 100% run scored lower (expected: too few trees at learning rate 0.3 with no early
  stopping, and hessian-scaled `min_child_weight`). This is the answer to "why not just more
  data" for the interview.
- **Leakage risk**: low. Early stopping must not see evaluation blocks.

### E4. Week 6 validation and leakage report (must, about 4 h; plan week 6 deliverable)

- **Setup**: one candidate model (Model N if E1 and E1b pass, otherwise Model S), under:
  1. a random split;
  2. a stratified split;
  3. a time split with a single cut (the current split);
  4. rolling origin.

  Report the inflation of each over rolling origin. Expected: the random split inflates
  sharply with neighbour features.
- **Selection leakage**: top 50 columns screened on all labelled data against train only, same
  model, measure the gap.
- **Deliberately leaked feature**: "failure rate of the same-`t_min` group, including other
  members' labels, no cut-off". Show that it inflates the score and how to detect it (importance
  spike, availability audit, the score collapses under the cut-off). This doubles as the lesson
  for E5.
- **Deliverable**: `docs/validation_report.md` (as the plan intends).
- Whether the user writes the leakage-lab code themself is their call (section 5).

### E5. Delayed-label features (if time, about 3 h)

- **Question**: does the recent observed failure rate help, for example over the last N parts
  that visited the same route or path, or over the same `t_min` neighbourhood?
- **Strict cut-off**: the label of part j is usable for part i only if `t_max_j < t_min_i -
  delay`. Here `t_max_j` stands in for the moment j's final result was known. Take `delay` = the
  median duration, as a margin for result reporting; this is an assumption, so state it.
- **Catch**: only half the parts in the population have labels (the Kaggle test parts do not). A
  deployed system would see every label. So the feature is noisier in training than in
  deployment. Note it, and do not "fix" it.
- **Unit test**: shift every label of a part that ends after the cut-off and assert the feature
  does not change.
- **Decision**: the shared rule. Expected gain is small (drift features at a 0.6% base rate
  are noisy). Drop E5 first if time is short.
- **Leakage risk**: very high, which is why the test is mandatory.

### E6. Tuning, plus one LightGBM comparison (must but bounded, about 4 h; plan week 8)

- **Setup**: Optuna TPE with a median pruner. Objective: mean over folds of PR-AUC, with recall
  at 1% logged. Search space: `max_depth` 3 to 8, `min_child_weight`, `subsample`,
  `colsample_bytree`, `reg_lambda`, `gamma`, learning rate 0.02 to 0.1 with early stopping
  (inner split as in E3), and the pass share from E3 with its neighbour value. Seeded. Stop per
  section 3.
- Then one LightGBM run with matched settings (`is_unbalance` or the same weights). Keep it only
  if it passes the shared rule against the tuned XGBoost.
- **Leakage risk**: low with folds. Test is excluded by the guard.

### E7. Drift handling and operating point (if time, about 2 h)

- Exponential recency weights (half-life of 1 or 2 fold blocks) against none; training window of
  everything against only the last 50%.
- Compare the stability of the operating point across blocks: the probability rule (1.96%)
  against the top-1% alert budget, measured by the spread of realised cost and recall per block.
- **Decision**: pick the operating rule that has the smaller worst-block cost, and state it in the
  pre-registration.

### E8. Final fit and one-shot test (must, about 2 h; plan week 8)

- Fit on train and valid with the chosen sampling, weights and settings.
- Number of trees = the median best iteration across folds, times the ratio of data sizes
  (about 1.2). State this as a heuristic.
- Odds-formula calibration, then the pre-registered rules. Run `final_test.py` once, for Model S
  and Model N.
- Part and time-block bootstrap intervals, slice table, cost sensitivity.

### E9. Importance and stability (if time; plan week 7 deliverable, about 4 h, can shrink to 2 h)

- Gain, permutation (on fold evaluation blocks) and SHAP for the final configuration, per fold.
- Overlap of the top 20 across folds. Aggregate by line and station, with the neighbour features
  as their own "non-station" group.
- A short note for a process engineer, with no causes claimed.

### E10. Error analysis, model card and case study (must, about 5 h; plan week 8)

- Misses by slice (route, next_close, neither), by line and path, and by time block. Read the 20
  worst misses and the 20 most confident false alarms.
- Model card per section 3. One-page case study whose headline is the validation story: what was
  leakage, what survived a time-ordered split, and how much the random split inflated scores.

**Order across weeks**:

- **Now to 2027-01-14 (slack)**: E1, E1b, E2, E3.
- **Plan week 6**: E4 (and E5 if ahead).
- **Plan week 7**: E9 and E6.
- **Plan week 8**: E7 (short), E8, E10.

If time runs short, drop E5, then E7, then shrink E9 to gain importance plus stability only.

---

## 5. What stays the user's own

- Theory reading and Practice items for weeks 6 to 8: the time-ordered validation reading, the
  toy correlated-features importance demo, and writing their own bootstrap. `src/bootstrap.py`
  already exists, so the practice is to write one independently. Whether the week 6 Practice
  "leakage lab" is coded by the user or folded into E4 is the user's decision. My suggestion: the
  user codes the selection-leakage part as practice, and E4 reuses it.
- All interview answers (weeks 6, 7 and 8 prompts), the recorded **mock interview** (week 8), and
  the self-test ratings for Checkpoint 1.
- The **manager item** from week 4: a named user group and a date for the internal rollout.
- Starting the **Backblaze download** (week 6). It is a background download on a poor network, so
  the user picks the size and timing.
- Updating the Google Sheet (hours, ratings, status). This document is a proposal next to the
  plan, not an edit of it.
- Everything under `exercises/*/work/`: hints and review only.
- The decisions only the user can make: whether Model N's assumptions are acceptable to present,
  whether to make a Kaggle late submission, and how many slack hours to invest before
  2027-01-14.

---

## 6. Assumptions and uncertainties

- The probe used labelled parts only. Including Kaggle test parts will change the gap
  distribution: gaps get smaller, and "close" may need to become gap 1 or 2. Rates will shift.
- I assume Kaggle test parts are interleaved in time with train. This is consistent with the
  competition description and with the Ids interleaving, but I have not checked it in this repo.
- The leaderboard numbers (top MCC about 0.5) and "categorical adds little" are from memory.
- The E2 fold sizes and the failure counts are estimates (the failure rate drifts by period).
- The effort hours assume the existing `src/` helpers (`load_features`, `bootstrap`,
  `calibration`, `evaluation`) are reused with little change.
- E1b may be inconclusive. If it is, present Model N as conditional and lead with Model S in the
  model card.

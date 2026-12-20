# Advisor B: best honest model for Bosch (Project 1, weeks 6 to 8)

> Working draft written by an Opus advisor on 2026-12-20, kept as the evidence behind [../roadmap.md](../roadmap.md). The roadmap wins where they differ. The probe scripts (`b_*.py`) ran from a scratch folder and are not in the repo; subtasks 6.1 to 6.3 in plan.md rebuild the findings in repo code. I replicated the categorical-column table and the 8% and 6% neighbour rates; the copy analysis is not yet replicated.

Scope: model performance only. No repo file was edited. All probes ran from the scratchpad
(scripts `b_*.py`, outputs `b_*.out` in the same folder). They read train and valid labels
only. Test-split labels are set to NULL inside every query and never printed. Valid has now
been viewed by these probes too, so it is no longer clean for final selection; see section 4.

---

## 0. Findings that change the previous proposal

### F1. The close-Id "neighbour" is not a neighbour. It is a second record of the same part.

`b_pair_values.py`, train split. For each part i, j is the next part in `(t_min, Id)` order
with Id gap 1 to 3. Controls are pairs with the same `t_min` but Id gap > 1000.

| pairs | n | shared date cols equal | shared numeric cols equal | whole numeric row identical | j has timestamps after i's last |
|---|---|---|---|---|---|
| close, i pass, j pass | 24,831 | 99.6% | 99.7% | 62.7% | 37.3% |
| close, **i fail, j pass** | 1,943 | 98.9% | 99.3% | 38.4% | **61.6%** |
| close, i pass, j fail | 97 | 99.9% | 99.9% | 39.2% | 60.8% |
| close, both fail | 221 | 100% | 100% | 90.5% | 9.5% |
| control, same t_min, far Id | 25,557 | 50 to 57% | 38% | 0% | 26 to 48% |

- Close-Id partners repeat the lower-Id record's timestamps and measurements almost exactly.
  Two different physical parts do not share about 180 measurements to the last digit. So the
  pair is one measurement history logged under two Ids, with the second record often
  **continuing after the first record's final timestamp**.
- The signal is one-directional. The lower-Id record fails at 8.7% (first in chain) and the
  higher-Id one at 0.73% (last in chain), with base 0.43% (`b_pairs.py`). (fail, pass) pairs
  outnumber (pass, fail) pairs 20 to 1. All the information flows from the later record to the
  earlier one. A copy made from a past record would be usable; that direction carries nothing.
- The most plausible reading, which I cannot prove, is a retest or rework log: a part fails, is
  re-entered, and gets a new record that inherits its history. Pass-pass copies (24,831) show
  that copies also arise for other reasons, so "copy exists" is strongly associated with
  failure but not caused by it alone.
- **The previous proposal's availability argument does not hold.** It said the partner "had
  already started before this part's final check" because `t_min_j = t_min_i`. That `t_min` is
  inherited from the copied history, not the moment the record was created. Its proposed
  cut-off (`t_min_j <= t_max_i`) is always true for these pairs, so it guards nothing.
- The Id-shuffle control works as expected. Shuffling Ids inside each `t_min` group drops the
  close-group rate to 1.07% (train) and 0.77% (valid), and the valid PR-AUC gain vanishes
  (0.046 against base 0.051). The signal is the Id adjacency, nothing else about timing.
- An Id-free key (same `t_min`, `t_max` and `n_dates`) does not recover it (`b_dupflag.py`).
  Lowest-Id duplicates fail at 1.02% against 0.65% (train) and 0.54% against 0.27% (valid).
  The key is too coarse because whole batches share it. Detecting true copies needs either Id
  adjacency or a value-level row hash.

### F2. Including the Kaggle test parts nearly doubles the reach of the neighbour signal

Built with `b_test_date_summary.py` in 58 s from the local `test_date.csv` (1,183,748 rows).
Gap 1 to 3 in `(t_min, Id)` order:

| population | train close parts / rate / share of failures | valid close parts / rate / share |
|---|---|---|
| labelled file only | 27,092 / 7.99% / 41.7% | 5,167 / 6.02% / 42.7% |
| labelled + Kaggle test | 47,129 / 8.50% / **77.3%** | 9,164 / 5.91% / **74.5%** |
| + "strict" (j has no timestamp after i's end) | 31,079 / 5.95% / 35.6% | 6,430 / 5.33% / 47.1% |

Copies are split between the two Kaggle files because Kaggle interleaved Ids. This is also
why Kaggle leaderboard scores were high: train labels sat next to test copies.

### F3. The categorical file is cheap and helps, through one column

- Cost: a streamed pyarrow conversion of `train_categorical.csv` took **91 s** and gives a
  **53 MB** Parquet (`b_cat_convert.py`). The previous "costs a lot" was wrong.
- Profile (`b_cat_profile.py`): 2,140 columns, 163 empty, 1,549 single-valued. These are
  presence flags, mostly redundant with route counts. Only 18 columns are multi-valued with at
  least 0.1% fill.
- One column matters. `L3_S32_F3854` sits at the route station. Inside the flagged route
  (`b_model_probe2.py`):

  | value | train parts / rate | valid parts / rate |
  |---|---|---|
  | T4 | 464 / 29.5% | 44 / 29.5% |
  | T2 | 1,924 / 26.5% | 338 / 28.1% |
  | T16 | 1,238 / 8.7% | 296 / 8.4% |
  | T8 | 317 / 1.6% | 217 / 0.5% |

  It splits the route group cleanly, and the split is stable from train to valid. Outside the
  route it is near base.
- Model effect on valid (`b_model_probe.py`). Base (flag + 51 counts) scores PR-AUC 0.051.
  Base + 18 categorical columns scores 0.076, a paired-bootstrap difference of +0.012 to
  +0.036. In a second run with a different row order it scored 0.070. `F3854` alone gives
  0.069. Recall at 1% alerts does not move (0.20). The gain is better ordering inside the
  route group, so it shows in PR-AUC and in cost, not in recall at 1%.

### F4. Ideas the probes argue against

- **Delayed-label recent failure rate** (window 10 units, delay 1, labels only from parts
  finished earlier): PR-AUC 0.032 against 0.051, interval -0.036 to -0.006. It hurts. Train
  prevalence (0.73%) is twice valid's (0.31%), so a level feature teaches the model the wrong
  base rate. Cut it as a feature. Use delayed labels only for prior correction (section 4).
- **Label-free line load** (parts starting in the same `t_min`, last 1 and 10 units): 0.0735
  against 0.0697, within noise.
- **Training regime** (base + categorical): 10% default 0.0708; 10% with early stopping (lr
  0.05, depth 4) 0.0738; 100% of passes default 0.0719; 100% with early stopping 0.0750. All
  are within noise. Best iterations with early stopping were unstable (7, 230, 69 at 100%).
  The week 4 finding "more passes is worse" was measured with the 702 raw columns. With about
  70 features, all passes is not worse. Tuning is not where the gain is.
- **Noise floor**: the same base + categorical configuration gave 0.0756 and 0.0697 in two
  scripts. Only the row order differed, which changes the subsample draw. Any valid difference
  below about 0.006 PR-AUC is noise until rows are fixed and the comparison is pooled over
  folds.

### F5. Repo facts that contradict the brief or the previous proposal

1. `docs/data/leakage_risks.md` risk 4 says "never use `Id` as a feature" and marks it
   guarded. Any Id-neighbour feature breaks a documented rule. That needs an explicit, logged
   decision, not a quiet exception.
2. CLAUDE.md says "Skip the categorical file unless everything else is finished". F3 is the
   evidence to change that rule. The user has already objected to skipping it.
3. The previous E3 hypothesis ("more passes is worse because of defaults") is partly right.
   The effect disappears without the 702 raw columns, even with default settings.
4. Previous E5 (delayed-label features) was rated "small gain"; the probe shows a loss.

---

## 1. Ranked research plan (expected value for honest performance, cost)

| # | Idea | Expected honest gain | Cost | Verdict |
|---|---|---|---|---|
| 1 | Categorical file (18 multi-valued columns, codes fit on train) | Valid PR-AUC +0.02 to +0.025 (about +40%); MCC +0.01 to +0.03; cost -1 to -2 pp | 2 h | **Do first** |
| 2 | Fixed row order, pooled rolling folds, label-availability purge | Not a score gain; makes every later decision real (noise floor about 0.006 today) | 3 h | **Must** |
| 3 | Operating point under drift (prior shift) | Cost -2 to -5 pp on test. Corrected probabilities overpredict about 2x on valid (mean 0.64 to 0.70% against 0.31% actual) because train prevalence is higher. | 1.5 h | **Must** |
| 4 | Neighbour / copy features (Model N), full population | Valid PR-AUC 0.051 to 0.199 (+cat 0.213); recall at 3% alerts 0.22 to 0.63; MCC 0.10 to 0.20; cost 87% to 53%. **Not legitimate as a production signal** (F1). | 3 h incl. write-up | Do as a labelled **dataset-conditional benchmark** and leakage case study, not the working model |
| 5 | Training regime: all passes, early stopping, fixed tree count | 0 to +0.005 PR-AUC, slightly better calibration | 1.5 h | Must, but small |
| 6 | Small Optuna on folds (Model S) | 0 to +0.005 | 2 h | Bounded; plan week 8 asks for it |
| 7 | Raw 702 columns back with a sane regime | 0 to +0.005 (weak L1_S24 signal; ablation found none) | 1 h | If time |
| 8 | Seed and model averaging (5 seeds, plus LightGBM) | +0 to +0.003, lower variance | 1 h | If time; seed-averaging is free and should be default |
| 9 | Copy features from a value hash (Model N variant) | Similar to #4 | 2 h | Only if the user wants a fuller Kaggle-style benchmark |
| - | Delayed-label rate features | Negative (F4) | - | Cut |
| - | Machine-load / station-window counts | Within noise (F4) | - | Cut after one fold check (already cheap in #2) |
| - | Station summaries, timing, path, missing flags | Week 3 and 5: none, timing hurts | - | Cut |
| - | SMOTE, CatBoost, neural nets, deep two-stage models | None expected; 18 categorical columns do not need CatBoost | - | Waste |
| - | Platt or isotonic calibration | Week 4: no better than the odds formula | - | Waste |
| - | More column screening | Week 3: no gain | - | Waste |

---

## 2. Legitimacy analysis

Prediction moment: the part has reached the final check, which is its last timestamp
`t_max`. Anything recorded for this part up to then is usable. Anything about other parts
must have existed by then.

| Feature group | Valid at the prediction moment? | Evidence |
|---|---|---|
| Route flag, route counts, raw numeric, timing, path | Yes (part's own history). Caveat: if `L3_S32` were a post-failure rework station (risk 6), the route is a symptom. Its timestamps precede the final check, so it is legitimate at this moment but useless as an early warning. | weeks 3 to 5 |
| Categorical `L3_S32_F3854` and the other 17 | Yes, same status as the route (part's own record, before the final check) | F3 |
| Label-free load (count of parts started) | Yes, past or concurrent starts only | F4 (no gain) |
| Delayed-label rates / prior | Yes, with cut-off `t_max_j < t_min_i - delay`. As a feature it hurts; as a prior correction it is useful. | F4 |
| Id-neighbour, lower-Id record looks forward to j | **No, as far as the data can show.** j is a copy of i's history, and 38 to 62% of copies have timestamps after i's final check. Nothing proves j's record existed at i's check. | F1 |
| Id-neighbour "strict" (j has no timestamp after i's end) | **Unproven.** It removes the provable future timestamps, but a copy record may still be created after the check with inherited times. Valid PR-AUC 0.149. | F1, F2 |
| Copy features from the later record's point of view (an earlier copy exists) | Yes, legitimate, but worthless (0.73% rate) | F1 |

Recommendation for presentation:

- **Model S (part-only + categorical) is the working model.** Every number in the headline
  comes from it.
- **Model N is a dataset-conditional benchmark**, reported in the validation report with three
  rows: labelled only, plus Kaggle test, and strict. Label it "valid only if record creation is
  simultaneous; the data shows it is not for at least about 40% of copies". It answers "what
  did Kaggle winners exploit, and why would it fail in a plant?" That is a stronger interview
  story than a bigger number.
- **Ship N only if** a data owner confirms that multiple records per serial exist at check
  time (for example, a split lot). That cannot happen here, so in practice N is never shipped.
  Do not let A's pipeline serve it as a default; at most as a flagged challenger in a demo.
- Update risk 4 and add **risk 11, "record copies under consecutive Ids"**, with the F1 table.
  Note that the time split keeps copies on one side (same `t_min`, ties stay together), while a
  random split does not. That ties directly into the week 6 split comparison: expect a large
  random-split inflation with Model N and a small one with Model S.

---

## 3. Honest expectation

Valid numbers below come from the probes. Test expectations assume the usual valid-to-test
drop seen in weeks 2 to 4 (PR-AUC about halves; cost gains about halve). These are guesses.

| Model | Valid (probe) | Expected on test |
|---|---|---|
| Current working (flag + counts + raw) | PR-AUC 0.036 to 0.045, cost 84 to 85% | PR-AUC 0.014, MCC 0.08, cost 93% (measured) |
| **S = flag + counts + categorical, regime fixed** | PR-AUC 0.070 to 0.076, MCC 0.11 to 0.17, cost 83 to 86% (theory rule, no tuning) | PR-AUC 0.02 to 0.03, MCC 0.09 to 0.13, cost 87 to 92% |
| N (labelled + Kaggle test neighbours) + categorical | PR-AUC 0.21, recall at 3% 0.64, MCC 0.20, cost 53% | PR-AUC 0.10 to 0.18, MCC 0.15 to 0.22, cost 55 to 70% |
| N strict | PR-AUC 0.149, MCC 0.17, cost 64% | in between |

Model S stays weak. About 75 to 80% of failures carry no part-level signal we have found. The
honest ceiling for S is probably MCC about 0.15 on any period. Say this plainly in the model
card. It is a finding, not a failure. Kaggle top MCC was about 0.5 (from memory, unverified),
on a random Id split that rewarded copies.

---

## 4. Evaluation protocol (improves the previous section 2)

1. **Fix determinism first.** Every loader sorts by `Id` (`load_features` already does; the
   probes did not, which caused a 0.006 swing). Use 3 seeds with subsampling, and average the
   seeds' scores as the model.
2. **Rolling-origin folds over train + valid** (946 k parts, 5,913 failures): expanding
   window, 4 evaluation blocks at the 40, 55, 70 and 85% quantiles of `t_min`, each 15% wide.
   **Purge by label availability, not by `t_min` distance**: a training part is used only if
   its `t_max` (when its label exists) is earlier than the block's start minus one median
   duration (3.7). This is the real rule for "no label from after the prediction moment".
   Evaluation blocks are never sampled. Same-`t_min` groups never straddle (copies stay
   together; add a test).
3. **Valid is now viewed too** (these probes read it). Treat the old valid split as one of the
   fold blocks, never as a stand-alone selector. Selection uses pooled fold metrics. Keep rule:
   pooled PR-AUC paired-bootstrap interval above 0 **and** no worse in 3 of 4 blocks.
4. **Inner early stopping** on the latest 15% of each fold's training data. Final tree count =
   the median best iteration across folds × (train+valid size / fold train size), capped at 2x.
5. **Prior-shift correction (new).** Apply the odds correction, then shift the log-odds so the
   mean prediction equals the trailing failure rate of parts whose labels are known at
   scoring time (for example the last 50 units before the block, delayed by 3.7). Test on the
   folds against no shift. That is the legitimate use of delayed labels.
6. **Operating rules, pre-registered**: (a) theory rule p ≥ 10/510 on the shifted
   probability; (b) a fixed alert budget (top 1% and top 3%). Pick the primary by worst-block
   realised cost on the folds.
7. **Bootstrap**: by part and by time block (20 blocks), and report the wider interval, plus
   the per-block spread. Make no ranking claims inside the wider interval.
8. **Final fit on train + valid**, then one locked test run (`final_test.md` written once, as
   the previous proposal said). Test was viewed for weeks 2 to 4 reporting, so call it a
   "viewed but not selected-on" holdout. Report both the pooled fold estimate and the test
   number. The previous proposal's lock and pre-registration are good. Keep them.
9. **Kaggle late submission**: optional, the user's call (account, upload). It is only
   comparable with Kaggle, never used for choices. If done, submit both S and N to show the
   gap.

---

## 5. Ordered experiment list

Budget: Project is 4.5 h a week in the plan (8 h per week in total). The user is about 3.5
weeks ahead. **Must-do about 15.5 h; if-time about 6 h.**

| # | Question | Setup | Metric and decision | Hours | Leakage risk | What would change the plan |
|---|---|---|---|---|---|---|
| X1 | Does the categorical gain survive in the repo pipeline? | Build step `categorical_codes`: stream CSV to Parquet once (keep `Id`); 18 multi-valued columns; codes from train (rare to NaN) | Pooled folds (X2) or valid once: PR-AUC paired interval > 0 | 2 | Low (codes fit on train only) | If F3854 is the whole gain, keep just that column (simpler serving) |
| X2 | Fold harness | `rolling_folds()` in `src/splits.py` with the label-availability purge and tests; rescore base, base + cat | Baseline table, per block and pooled | 3 | Low with the tests | If block spread exceeds 3x, make recall at an alert budget the selector |
| X3 | Model N benchmark + legitimacy write-up | Test date summary into the build; gap features (labelled only, full, strict); risk 11 with the F1 table; Id-shuffle control | Fold metrics for 3 variants; no selection decision rides on it | 3 | High by design; documented | If a data owner could confirm simultaneous records, promote N to a challenger |
| X4 | Regime | 10% vs 100% passes, early stopping, depth {3, 4, 6}, on S | Pooled PR-AUC and cost; pick the cheapest within 1 SE | 1.5 | Low | - |
| X5 | Operating point under drift | Odds correction ± prior shift; theory rule vs budget | Worst-block cost; MCC | 1.5 | Medium (delayed-label cut-off; unit test) | If prior shift does not help, use the alert budget as primary |
| X6 | Final fit + one-shot test + model card numbers | Pre-registered; S as headline, N as benchmark row | Locked report | 2.5 | Low | - |
| X7 | Split comparison for week 6 | S and N under random, stratified, time, rolling | Inflation per split | 2 (the plan's week 6 project hours) | Intentional | - |
| If time: X8 | Optuna, 40 trials max on S | TPE, pruner, objective = pooled PR-AUC | Stop: 20 trials without beating 1 SE, or 2 h | 2 | Low | - |
| If time: X9 | Raw 702 columns + LightGBM + 5-seed average | Matched settings | Same keep rule | 2 | Low | - |
| If time: X10 | Value-hash copy features for N | Row hash over numeric + date per part (pyarrow batches) | Benchmark only | 2 | High | - |

**Stopping criteria**: stop adding to S when two consecutive candidates fail the keep rule
(X8 and X9 are those candidates). Stop tuning at 20 trials without beating one SE. Declare the
ceiling when the fold spread is larger than every remaining candidate's gain. That is likely
already true after X4.

---

## 6. Interface for advisor A's pipeline

- **Entry point**: `predict(parts: DataFrame, context: Context | None) -> DataFrame` with
  columns `Id, score_raw, p_calibrated, flag, rank_pct, model_id`. It is pure (no global
  state) and batch-oriented.
- **Inputs, Model S**: per part `Id`, the 968 numeric columns (for the station counts and the
  route flag), the 18 categorical columns, and nothing from other parts. The date columns are
  not needed by S unless later experiments add them.
- **Inputs, Model N only**: `context` = table `(Id, t_min, t_max)` of all records known at
  scoring time, labelled or not. The function must refuse (raise) if `context` is missing for
  N, and must never read labels.
- **Prior correction**: an optional `prior` (trailing failure rate known at scoring time),
  given by the pipeline. The model does not fetch labels itself.
- **Saved artefact** (one folder per model): booster file; `feature_list` in order;
  categorical code maps; kept-column list; `pass_share` and `scale_pos_weight` (needed for the
  odds correction); operating rule (cost ratio 10:500, threshold or budget); training window
  (`t_min` range) and training prevalence; fold metrics with intervals; library versions;
  seeds; git commit; input schema hash; and **`legitimacy_class`: `part_only` or
  `dataset_conditional`**.
- **Model-agnostic**: the feature builder (separate from the estimator), calibration (it takes
  raw scores and metadata), operating rules, metrics, the bootstrap and the slice reports. They
  take score columns and `Id`, never a model object. A LightGBM or logistic model then fits the
  same contract.

---

## 7. What stays the user's own work

- Theory and Practice for weeks 6 to 8: the time-validation reading, the leakage lab
  (selection leakage, the deliberately leaked feature), the toy correlated-features importance
  demo, and an independent bootstrap. Suggestion: the user writes the leakage lab and uses
  **the copy finding (F1) as their "detected leak" example**. It is real, not staged.
- The decision on whether to present Model N at all, the risk 4 rule change, and whether to
  make a Kaggle late submission.
- All interview answers, the mock interview and the Checkpoint 1 ratings.
- `exercises/*/work/`: hints and review only.
- Writing the model card's limitations paragraph in their own words, especially "75 to 80% of
  failures show no part-level signal".

---

## 8. Uncertainties

- The rework reading of F1 is the most plausible, but it is unproven. The table proves copies
  and future timestamps, not why the copies exist.
- The numbers are a single valid period with probe-quality code (no fixed row order in probe
  1). Expect ±0.006 PR-AUC noise.
- Test expectations are extrapolated, not measured.
- The Kaggle top MCC (about 0.5) and "magic feature" history are from memory.
- I did not convert `test_categorical` or `test_numeric`. S does not need them. N's value-hash
  variant (X10) would need `test_numeric`.

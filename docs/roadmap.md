# Roadmap: from week 6 (revised 2026-12-20)

This replaces the Project 1 plan from week 6 onward, and changes parts of Phase 2 that overlap. [plan.md](plan.md) holds the matching week-by-week text. The detail behind each choice is in two advisor reports written by Opus: [advisors/model.md](advisors/model.md) (best model) and [advisors/mlops.md](advisors/mlops.md) (end-to-end product). They are working drafts; where they differ from this file, this file wins.

## 1. Why it changed

Weeks 1 to 5 gave an honest but weak model: test PR-AUC about 0.014 against a prevalence of 0.004, MCC about 0.08, cost 93% of flagging nothing. The week 5 ablation showed that no feature family built from a part's own numeric and date columns beats the route flag plus the route counts. Two things were still untried, and the user asked for two targets:

1. **Learn machine learning engineering by building an end-to-end product with MLOps components** (not only a notebook model).
2. **Get the best model we honestly can**, not only a study exercise.

What the advisors found (what I replicated is marked **R**):

- **Parts near each other in `Id` and time fail far more often (R).** Sorted by first timestamp, then `Id`, a part whose next part has an `Id` at most 3 higher fails at 7.99% in train and 6.02% in valid, against 0.44% and 0.18% for the rest. It holds about 42% of failures. The first plan took this for a legitimate neighbour feature.
- **It is not a neighbour; it is a copy of the same part's record.** Close-`Id` partners share 99.7% of numeric values and 99.6% of timestamps; the earlier record fails at 8.7%, the later at 0.73%; in 38% to 62% of pairs the later record has timestamps after the earlier part's final check; shuffling `Id`s inside a start-time group removes the signal. So it cannot be known at the prediction moment. This probably explains the high Kaggle scores (random `Id` split). Rebuilt in repo code (subtask 6.3: [neighbour_copies.md](results/neighbour_copies.md), [neighbour_benchmark.md](results/neighbour_benchmark.md)) with the same numbers. Recorded as leakage risk 11.
- **The categorical file helps through one column (R).** It converts in 91 s to 53 MB. Of its 2,140 columns, 18 take more than one value. `L3_S32_F3854` splits the flagged route: values T2 and T4 fail at 26% to 30%, T16 at about 8.5%, T8 at 0.5% to 1.6%, with the same pattern in train and valid. Valid PR-AUC rose from 0.051 to about 0.070 to 0.076 (paired interval +0.012 to +0.036, probe quality).
- **Not helpful:** delayed-label failure rates (hurt, because the base rate drifts), line-load counts, early stopping and all passes (within noise). "More passes is worse" only happened with the 702 raw columns. (Corrected 22 Dec 2026 by subtask 7.1: it comes from the default XGBoost setting and happens without the raw columns too; a gentler setting raises pooled PR-AUC from 0.063 to 0.079. See [training_regime.md](results/training_regime.md).)
- **Noise floor:** the same configuration scored 0.0756 and 0.0697 when only the row order changed. Differences below about 0.006 PR-AUC mean nothing until row order is fixed and results are pooled over folds.
- **Test has been viewed** in six reports and cited in week 3 feature decisions. It is a "viewed but not selected-on" holdout from now on.

## 2. Decisions (2026-12-20)

| Decision | Reason |
|---|---|
| **The XGBoost model** (route flag, route counts, the categorical columns, and since 22 Dec 2026 the 702 raw columns, see [raw_columns_retest.md](results/raw_columns_retest.md)) is the working model. | Everything in it is part-only and known at the final check. |
| **Neighbour model** (adds the `Id`-neighbour features) is a labelled benchmark and the leakage case study, never the default. `legitimacy_class = dataset_conditional`. | The copies are not provably available at the prediction moment. |
| The categorical file is in, replacing the old "skip it" rule. | Cheap, and it adds signal. |
| Optuna, LightGBM and raw columns are optional extras. **Changed 24 Dec 2026:** a Bayesian search (scikit-optimize) over sampling, weight and trees replaced the settings of the XGBoost model ([bayes_search.md](results/bayes_search.md)). | Probes showed tuning is not where the gain is. In 8.1, dropping the failure weight alone already gave most of the gain (0.104 to 0.110 against 0.088). |
| SMOTE (tested 24 Dec 2026, worse than the XGBoost model: [sampling_methods.md](results/sampling_methods.md)), CatBoost, the delayed-label feature, timing features, station summaries and Platt or isotonic calibration are cut. | No gain measured (weeks 3 to 5, advisor probes), or expected. |
| **New:** a foundation-model comparison with NVIDIA's pretrained tabular models (section 5). | The user asked for something other than XGBoost; it is a real comparison against the working model. |
| The product (section 6) is built on Bosch; Docker, cloud, Spark and the MLflow registry stay for Backblaze. | Avoids doing everything twice. |
| Prediction moment: the part has reached the final check. Not an early warning. | The route and categorical signals come from stations before it, but only the last timestamp ends the record. |

## 3. Test discipline (new rules)

1. Label test "viewed" in PROGRESS.md and the model card. No choice made after 2026-12-20 may use it.
2. All selection runs on rolling-origin folds inside train and valid: expanding window, four evaluation blocks at the 40%, 55%, 70% and 85% quantiles of `t_min`, each 15% wide, never sampled. A training part counts only if its `t_max` is earlier than the block start minus one median part duration (4.49 over train and valid), so no label is used before it exists. Same-start-time groups never straddle a boundary. A guard raises if a test `Id` reaches a fitting or selection function.
3. Valid was read by advisor probes; treat it as one fold block, never as a stand-alone selector.
4. Keep rule for any feature or setting: the pooled PR-AUC paired-bootstrap interval is above 0 and it is no worse in 3 of 4 blocks. Three seeds with subsampling, scores averaged.
5. Operating points are fixed before the final run: the theory rule p at least 10/510 on the odds-corrected probability, shifted so the mean prediction matches the trailing failure rate known at scoring time; and a fixed alert budget (top 1% and 3% per batch). The one with the smaller worst-block cost on the folds is primary. **Decided 22 Dec 2026 (7.2):** the theory rule without the shift. It has the lowest worst-block cost (86.2%), and the shift did not help. **Changed 24 Dec 2026 (8.1):** with the new settings of the XGBoost model the same criterion picks the rule with the shift (worst block 85.9% against 86.5%, [operating_point.md](results/operating_point.md)). It needs the recent failure rate, so labels must keep arriving.
6. Bootstrap by part and by time block (20 blocks); report the wider interval.
7. Pre-register the final pipeline (commit hash, features, settings, rules) in `docs/final_evaluation_protocol.md`, then run `scripts/experiments/final_test.py` once. It writes `docs/results/final_test.md` and refuses to run if that file exists. Report the pooled fold estimate and the test number side by side. Run it only after 7.4 is decided. Proposed 22 Dec 2026, for the user to decide: also report the score without the four `L3_S38` columns, because they mostly mark second records of a part ([s38_copies.md](results/s38_copies.md)). Proposed 24 Dec 2026, also for the user to decide: report both the fixed the XGBoost model and the XGBoost model retrained on a fixed schedule with labels as they arrive, because retraining ten times per block instead of once raised pooled PR-AUC on the folds from 0.112 to 0.148 (0.088 to 0.122 with the settings of week 7) ([retraining_probe.md](results/retraining_probe.md), limits in [retraining_checks.md](results/retraining_checks.md)). The schedule and the label delay must be written into the protocol before the run.

## 4. The work, by week

The subtasks sit inside the weeks of [plan.md](plan.md); the exact text, done-when checks and interview questions are there. Hours are project hours. The timeline is not strict: a week may take more than one calendar week, and if extra weeks are used, Phase 2 and 3 simply start later. **Must** = needed for the working model and the minimum product; **if time** = after the must items.

| Week | Subtasks (hours) | Priority |
|---|---|---|
| 6, validation | 6.1 rolling folds and the test guard (3); 6.2 categorical columns (2); 6.3 neighbour benchmark and risk 11 evidence (3); 6.4 validation report (4); 6.5 Kaggle test submission file (4, your request) | Must (16 h) |
| 7, importance | 7.1 training regime (1.5); 7.2 operating point under drift (1.5); 7.3 importance and stability (4, can shrink to 2); 7.4 NVIDIA foundation-model comparison (5, time-boxed); 7.5 detailed document comparing the XGBoost model and the NVIDIA model (added 26 Dec 2026, drafted); 7.6 a clearer name for model "S" (done); 7.7 three steps to improve the XGBoost model: fewer columns, new information, significant samples (both added 26 Dec 2026, before 8.3; 7.7 done, the XGBoost model unchanged) | Must (12 h plus 7.5 to 7.7) |
| 8, final | 8.1 sampling methods and Bayesian search (done 24 Dec 2026, replaced the optional extras); 8.2 error analysis (2); 8.3 final fit and the one-shot test (2.5); 8.4 model card and case study (3). Checkpoint 1. | Must except 8.1 (9.5 h) |
| 8b, product part 1 | 8b.1 shared feature function with parity test (3); 8b.2 train command and bundle (5); 8b.3 batch scorer with validation (3) | Must (11 h) |
| 8c, product part 2 | 8c.1 synthetic data and CI (4); 8c.2 FastAPI service with parity test (4); 8c.3 architecture note (1) | Must (9 h) |
| 8d, full product | 8d.1 tracking and registry (4); 8d.2 monitoring library (4); 8d.3 replay with three retraining policies (6). 8d.4 (neighbour model in the service, runbook) was removed on 26 Dec 2026 | If time (14 h) |

Must items add up to about 53 hours (weeks 6 to 8c, including the submission file), the full product adds about 14 more, and 8.1 up to 2. The model track comes before the product because the product serves the chosen model. If time runs short, drop in this order: 8.1, the second half of 8d, the shrink of 7.3, and the API (8c.2) last. Do the tracking and registry part of 8d before Phase 2 week 11 and the monitoring and replay part before week 15, because the revised weeks 11, 12, 13 and 15 reuse them; if not done by then, that Phase 2 week does it at the original cost.

## 5. Foundation-model comparison (subtask 7.4)

**Done 26 Dec 2026: no-go.** Kumo Tabular (large, 100 columns, 8 draws) reaches PR-AUC 0.1184 against 0.1116 for the XGBoost model, but is worse in 2 of 4 blocks and does not improve recall at 3% alerts or cost ([result](results/foundation_model.md), [more columns, time and memory](results/foundation_model_columns.md), [stations](results/foundation_model_stations.md)). The XGBoost model stays the model. Kumo Relational was not tried. [foundation_model_plan.md](foundation_model_plan.md) has the sourced limits, steps, decision rule and the answered limits table, and replaces the method below where they differ.

**Why:** XGBoost is what everyone has already applied to Bosch. NVIDIA publishes pretrained in-context models for tabular data, so the question is whether one beats the working model, or gives a cheap strong baseline, on our time-ordered folds.

**Candidates** (from the NVIDIA documentation pages, checked 2026-12-20):

- **Kumo Tabular** ([page](https://docs.nvidia.com/sdgm/structured-data-models/models/kumo-tabular)): one table, no training or tuning; you give labelled context rows and unlabelled query rows. Pretrained on contexts up to 60,000 rows and up to 100 columns; accuracy may degrade beyond. Three sizes (27M, 61M, 214M parameters). Public weights on Hugging Face (`nvidia/Kumo-Tabular`, OpenMDW-1.1), runnable through the SDM library on CPU or GPU, or as a container. No GPU requirement stated.
- **Kumo Relational** ([page](https://docs.nvidia.com/sdgm/structured-data-models/models/kumo-relational)): about 30M parameters; predicts a target from rows linked through keys, without flattening, and each row may see only records available at its prediction time. Limits are on another page (check before use).

**Why the XGBoost model fits:** the route flag, 51 route counts and 18 categorical columns are about 70 columns, under Kumo Tabular's limit of 100. (Since 22 Dec 2026 the XGBoost model also has the 702 raw columns, 767 in total. For Kumo, use at most 100 columns chosen inside each fold's training part, and score XGBoost on the same columns next to the full XGBoost model.) Relational fits the idea of parts linked to their station visits, but needs the tables built by hand.

**Method:**

1. Survey (0.5 h): read the limits page for each model; check hardware and download size (poor network); measure speed on 1,000 rows. Stop if it cannot score a fold block in reasonable time.
2. Context: all train failures plus passes to a total of at most 60,000 rows (this is the same kind of downsampled context as our 10% sample, so apply the odds correction and check calibration).
3. Features: XGBoost model columns only, chosen on train only. Optional second run with the top raw `L1_S24` columns up to 100 columns.
4. Score the same rolling folds as XGBoost. Compare PR-AUC, recall at 1% and 3% alerts, cost under the pre-registered rule, calibration, with the paired bootstrap. Record wall time, hardware and download size.
5. Optional (1.5 h): Kumo Relational on the same task.

**Time-box:** 5 hours in all. **Done when:** PROGRESS.md has a go or no-go with the numbers against the XGBoost model, and the limits from the plan's old table (context size, column limit, synthetic pretraining, missing values, distribution shift, imbalance, hardware) are answered one by one. **Honest limit:** one anonymized competition dataset says little about other problems; do not put the result on the CV unless it holds on the time-ordered folds.

## 6. The end-to-end product (weeks 8b to 8d)

**Shape:** one feature function used by training, batch scoring and the API; a train command that saves a bundle (booster, frozen feature spec, calibration, operating rule, metadata with commit, data hash, seeds, library versions, `legitimacy_class`); a batch scorer; a stateless FastAPI service that returns the calibrated probability, the flag and the rule, the top three stations (from XGBoost `pred_contribs` summed per station), the model version and which model ran; a registry file (champion and challenger, promote and rollback); a monitoring library (PSI, KS effect sizes, station fill rates, route and path rates, alert rate, observed over expected calibration, recall at the alert budget per window sized by failure count); a replay of the time order with delayed labels that compares never, scheduled and triggered retraining; CI on synthetic data.

**Tool choices:** keep `src/build.py` as the pipeline; run files by path (`python src/train.py`), not with `python -m` (your choice, 25 Dec 2026); a data manifest (sha256, row counts) instead of DVC because the data cannot be shared; hand-written schema checks; settings in `config.json`, read only by `src/config.py`; MLflow tracking on local SQLite; no Docker and no cloud on Bosch (the Windows setup and the image size make it poor value; week 14 and 16 do it on Backblaze).

**Quality gates:** parity tests (feature, score, API against batch); an as-of test (adding parts that start later never changes a score); train-only fitting; the test-split guard from section 3; reproducibility (same config twice gives the same hashes and predictions within 1e-6, with fixed threads); metric regression on synthetic data; input validation; and a public-repo check that no data or model file is tracked. CI never sees real data.

**What you must do yourself:** `uv add` for MLflow, FastAPI, pydantic and uvicorn (editing `pyproject.toml` is blocked for me), and any Docker step.

## 7. What counts as a working model, and when to stop

- **Deliverable:** the XGBoost model and the bundle that serves it, the pre-registered operating rules, a model card that states the prevalence per period, the prediction moment, that test was viewed, the intervals (part and time-block), the fold spread, calibration, performance by slice (route, categorical value, neither), and the limits (anonymized, 2016 Kaggle data, not deployed).
- **Update 22 Dec 2026:** on the rolling folds the XGBoost model now has PR-AUC 0.0880, MCC 0.216 and cost 81.1% at the chosen rule. Prevalence there is 0.616%, so do not compare these directly with the test expectation below, which was written before 7.1.
- **Update 24 Dec 2026:** with the settings of 8.1, PR-AUC 0.1116, MCC 0.213 and cost 80.8% on the same folds. The ranking improved, the cost hardly did.
- **Final test, 27 Dec 2026:** PR-AUC 0.0301, MCC 0.108, cost 90.9% ([final_test.md](results/final_test.md)). This is inside the first guess below, and far under the fold numbers above. The test period has now been used: any later score on it is labelled "period already seen".
- **Honest expectation (guess, not measured, 20 Dec 2026):** the XGBoost model about PR-AUC 0.02 to 0.03, MCC 0.09 to 0.13, cost 87% to 92% on test. About 75% to 80% of failures carry no part-level signal we have found. Neighbour model on valid reaches PR-AUC about 0.2 and cost about 54%, which is why it is a benchmark and not a model.
- **Stop adding to the XGBoost model** when two consecutive candidates fail the keep rule, when 20 tuning trials fail to beat one standard error, or when the fold spread is larger than the gain of every remaining candidate. The foundation-model comparison is the last candidate family.
- If the XGBoost model stays near MCC 0.1, say so: the main deliverables are then the validation report (inflation measured under each split, the copy leak found and explained), the product, and the foundation-model finding.

## 8. What stays yours

Theory and practice items in the plan, including the leakage lab (suggested: use the copy finding as your detected leak) and the toy correlated-features demo; all interview answers and the mock interview; the Checkpoint 1 ratings; the manager item; the Backblaze download; updating the Google Sheet (this roadmap and the revised weeks make the sheet stale: the sheet's weeks 6 to 8 and 11 to 15 need the same changes); `exercises/*/work/`; whether to make a Kaggle late submission (optional, an external check only, never used for choices); and the decision to present Neighbour model at all.

## 9. Uncertainties

- The copy finding was rebuilt in repo code in subtask 6.3 and matches the advisor's probes. The "rework log" reading of why the copies exist is unproven.
- Valid numbers are probe-quality; expect about 0.006 PR-AUC noise. Test expectations are extrapolated.
- Leaderboard MCC of about 0.5 and "magic feature" history are from memory.
- Kumo Tabular: answered on 26 Dec 2026, see the limits table in [foundation_model_plan.md](foundation_model_plan.md).
- MLflow and FastAPI sizes, and whether the Linux XGBoost wheel pulls a large GPU library (relevant only to Docker), are unverified.

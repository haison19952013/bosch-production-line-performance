# Roadmap: from week 6 (revised 2026-12-20)

This replaces the Project 1 plan from week 6 onward, and changes parts of Phase 2 that overlap. [plan.md](plan.md) holds the matching week-by-week text. The detail behind each choice is in two advisor reports written by Opus: [advisors/model.md](advisors/model.md) (best model) and [advisors/mlops.md](advisors/mlops.md) (end-to-end product). They are working drafts; where they differ from this file, this file wins.

## 1. Why it changed

Weeks 1 to 5 gave an honest but weak model: test PR-AUC about 0.014 against a prevalence of 0.004, MCC about 0.08, cost 93% of flagging nothing. The week 5 ablation showed that no feature family built from a part's own numeric and date columns beats the route flag plus the route counts. Two things were still untried, and the user asked for two targets:

1. **Learn machine learning engineering by building an end-to-end product with MLOps components** (not only a notebook model).
2. **Get the best model we honestly can**, not only a study exercise.

What the advisors found (what I replicated is marked **R**):

- **Parts near each other in `Id` and time fail far more often (R).** Sorted by first timestamp, then `Id`, a part whose next part has an `Id` at most 3 higher fails at 7.99% in train and 6.02% in valid, against 0.44% and 0.18% for the rest. It holds about 42% of failures. The first plan took this for a legitimate neighbour feature.
- **It is not a neighbour; it is a copy of the same part's record.** Close-`Id` partners share 99.7% of numeric values and 99.6% of timestamps; the earlier record fails at 8.7%, the later at 0.73%; in 38% to 62% of pairs the later record has timestamps after the earlier part's final check; shuffling `Id`s inside a start-time group removes the signal. So it cannot be known at the prediction moment. This probably explains the high Kaggle scores (random `Id` split). Not replicated by me, from the advisor's probes. Recorded as leakage risk 11.
- **The categorical file helps through one column (R).** It converts in 91 s to 53 MB. Of its 2,140 columns, 18 take more than one value. `L3_S32_F3854` splits the flagged route: values T2 and T4 fail at 26% to 30%, T16 at about 8.5%, T8 at 0.5% to 1.6%, with the same pattern in train and valid. Valid PR-AUC rose from 0.051 to about 0.070 to 0.076 (paired interval +0.012 to +0.036, probe quality).
- **Not helpful:** delayed-label failure rates (hurt, because the base rate drifts), line-load counts, early stopping and all passes (within noise). "More passes is worse" only happened with the 702 raw columns.
- **Noise floor:** the same configuration scored 0.0756 and 0.0697 when only the row order changed. Differences below about 0.006 PR-AUC mean nothing until row order is fixed and results are pooled over folds.
- **Test has been viewed** in six reports and cited in week 3 feature decisions. It is a "viewed but not selected-on" holdout from now on.

## 2. Decisions (2026-12-20)

| Decision | Reason |
|---|---|
| **Model S** (route flag, route counts, the categorical columns) is the working model. | Everything in it is part-only and known at the final check. |
| **Model N** (adds the `Id`-neighbour features) is a labelled benchmark and the leakage case study, never the default. `legitimacy_class = dataset_conditional`. | The copies are not provably available at the prediction moment. |
| The categorical file is in, replacing the old "skip it" rule. | Cheap, and it adds signal. |
| Optuna, LightGBM and raw columns are optional extras. | Probes showed tuning is not where the gain is. |
| SMOTE, CatBoost, the delayed-label feature, timing features, station summaries and Platt or isotonic calibration are cut. | No gain measured (weeks 3 to 5, advisor probes), or expected. |
| **New:** a foundation-model comparison with NVIDIA's pretrained tabular models (section 5). | The user asked for something other than XGBoost; it is a real comparison against the working model. |
| The product (section 6) is built on Bosch; Docker, cloud, Spark and the MLflow registry stay for Backblaze. | Avoids doing everything twice. |
| Prediction moment: the part has reached the final check. Not an early warning. | The route and categorical signals come from stations before it, but only the last timestamp ends the record. |

## 3. Test discipline (new rules)

1. Label test "viewed" in PROGRESS.md and the model card. No choice made after 2026-12-20 may use it.
2. All selection runs on rolling-origin folds inside train and valid: expanding window, four evaluation blocks at the 40%, 55%, 70% and 85% quantiles of `t_min`, each 15% wide, never sampled. A training part counts only if its `t_max` is earlier than the block start minus one median part duration (3.7), so no label is used before it exists. Same-start-time groups never straddle a boundary. A guard raises if a test `Id` reaches a fitting or selection function.
3. Valid was read by advisor probes; treat it as one fold block, never as a stand-alone selector.
4. Keep rule for any feature or setting: the pooled PR-AUC paired-bootstrap interval is above 0 and it is no worse in 3 of 4 blocks. Three seeds with subsampling, scores averaged.
5. Operating points are fixed before the final run: the theory rule p at least 10/510 on the odds-corrected probability, shifted so the mean prediction matches the trailing failure rate known at scoring time; and a fixed alert budget (top 1% and 3% per batch). The one with the smaller worst-block cost on the folds is primary.
6. Bootstrap by part and by time block (20 blocks); report the wider interval.
7. Pre-register the final pipeline (commit hash, features, settings, rules) in `docs/final_evaluation_protocol.md`, then run `scripts/experiments/final_test.py` once. It writes `docs/results/final_test.md` and refuses to run if that file exists. Report the pooled fold estimate and the test number side by side.

## 4. Work packages

Hours are project hours. The plan gives about 4.5 project hours a week; the slack before week 6 (20 Dec to 13 Jan) and any extra hours you choose to spend make up the rest. **Must** = needed for the working model and the minimum product. **If time** = after the must items.

| WP | What | Hours | Priority | When |
|---|---|---|---|---|
| WP1 | **Foundations**: `rolling_folds()` in `src/splits.py` with the label-availability purge and tests; the `categorical_codes` build step (18 columns, codes fit on train, rare to missing); training regime on S (10% vs 100% passes, early stopping, depth 3, 4, 6); operating point and prior shift. | 8 | Must | slack |
| WP2 | **Product MVP** (M1 to M5 in [advisors/mlops.md](advisors/mlops.md)): one shared `build_features` with a parity test; `src.train --config` writing a bundle with metadata; batch scorer with input validation; synthetic Bosch-like data with CI; FastAPI service with an API-versus-batch parity test; architecture note. | 20 | Must | slack, then week 6 |
| WP3 | **Model N benchmark and write-up**: test date summary into the build, gap features (labelled only, with Kaggle test parts, strict), Id-shuffle control, risk 11 evidence rebuilt in repo code. | 3 | Must | slack |
| WP4 | **Foundation-model comparison** (section 5). | 5 | Must (timeboxed) | week 7 |
| WP5 | **Validation report** (week 6): S and N under random, stratified, time-ordered and rolling splits; selection-leakage demonstration; the copy finding as the worked "detected leak". | 4 | Must | week 6 |
| WP6 | **Importance and stability** (week 7): gain, permutation (on fold blocks), SHAP, top 20 across folds, grouped by line and station, neighbour features as their own non-station group; the process-engineer note. | 4 | Must, can shrink to 2 | week 7 |
| WP7 | **Final fit and one-shot test**: train plus valid, median best iteration times the data ratio, locked run, model card, one-page case study. | 5 | Must | week 8 |
| WP8 | **Full product** (M6 to M10): Model N in the contract with a server-side cut-off and fallback to S; MLflow tracking on local SQLite and a `registry.json` with promote and rollback; monitoring library; replay simulation with three retraining policies; model card and runbook. | 20 | If time | weeks 8 to 15 (freed Project 2 hours) |
| WP9 | Optuna (at most 40 trials) on S, raw columns with LightGBM, 5-seed average, value-hash copy features. | 6 | If time | week 7 or 8 |

Must items add up to about 49 hours; the full product adds about 20, the extras about 6. That is more than the plan's weeks 6 to 8 (13.5 project hours) allow. It fits only if the slack hours go to WP1 to WP3 and the first part of WP2, and the rest is spread as above. If hours run short, drop in this order: WP9, the second half of WP8, the shrink of WP6, M5 (the API) last.

**Order of work**

1. Now to 13 Jan: WP1, WP3, and WP2 up to the batch scorer.
2. Week 6 (14 Jan): WP5 and the synthetic data and CI part of WP2.
3. Week 7 (21 Jan): WP4, WP6, the API part of WP2.
4. Week 8 (28 Jan): WP7. Checkpoint 1.
5. Weeks 9 to 15: WP8 inside the re-scoped Phase 2 weeks (see [plan.md](plan.md)). Do the tracking and registry part before week 11 and the monitoring and replay part before week 15, because the revised weeks 11, 12, 13 and 15 reuse them. If a part is not done by then, that Phase 2 week does it instead (at the original cost) and nothing else changes.

## 5. Foundation-model comparison (WP4)

**Why:** XGBoost is what everyone has already applied to Bosch. NVIDIA publishes pretrained in-context models for tabular data, so the question is whether one beats the working model, or gives a cheap strong baseline, on our time-ordered folds.

**Candidates** (from the NVIDIA documentation pages, checked 2026-12-20):

- **Kumo Tabular** ([page](https://docs.nvidia.com/sdgm/structured-data-models/models/kumo-tabular)): one table, no training or tuning; you give labelled context rows and unlabelled query rows. Pretrained on contexts up to 60,000 rows and up to 100 columns; accuracy may degrade beyond. Three sizes (27M, 61M, 214M parameters). Public weights on Hugging Face (`nvidia/Kumo-Tabular`, OpenMDW-1.1), runnable through the SDM library on CPU or GPU, or as a container. No GPU requirement stated.
- **Kumo Relational** ([page](https://docs.nvidia.com/sdgm/structured-data-models/models/kumo-relational)): about 30M parameters; predicts a target from rows linked through keys, without flattening, and each row may see only records available at its prediction time. Limits are on another page (check before use).

**Why Model S fits:** the route flag, 51 route counts and 18 categorical columns are about 70 columns, under Kumo Tabular's limit of 100. Relational fits the idea of parts linked to their station visits, but needs the tables built by hand.

**Method:**

1. Survey (0.5 h): read the limits page for each model; check hardware and download size (poor network); measure speed on 1,000 rows. Stop if it cannot score a fold block in reasonable time.
2. Context: all train failures plus passes to a total of at most 60,000 rows (this is the same kind of downsampled context as our 10% sample, so apply the odds correction and check calibration).
3. Features: Model S columns only, chosen on train only. Optional second run with the top raw `L1_S24` columns up to 100 columns.
4. Score the same rolling folds as XGBoost. Compare PR-AUC, recall at 1% and 3% alerts, cost under the pre-registered rule, calibration, with the paired bootstrap. Record wall time, hardware and download size.
5. Optional (1.5 h): Kumo Relational on the same task.

**Time-box:** 5 hours in all. **Done when:** PROGRESS.md has a go or no-go with the numbers against Model S, and the limits from the plan's old table (context size, column limit, synthetic pretraining, missing values, distribution shift, imbalance, hardware) are answered one by one. **Honest limit:** one anonymized competition dataset says little about other problems; do not put the result on the CV unless it holds on the time-ordered folds.

## 6. The end-to-end product (WP2 and WP8)

**Shape:** one feature function used by training, batch scoring and the API; a train command that saves a bundle (booster, frozen feature spec, calibration, operating rule, metadata with commit, data hash, seeds, library versions, `legitimacy_class`); a batch scorer; a stateless FastAPI service that returns the calibrated probability, the flag and the rule, the top three stations (from XGBoost `pred_contribs` summed per station), the model version and which model ran; a registry file (champion and challenger, promote and rollback); a monitoring library (PSI, KS effect sizes, station fill rates, route and path rates, alert rate, observed over expected calibration, recall at the alert budget per window sized by failure count); a replay of the time order with delayed labels that compares never, scheduled and triggered retraining; CI on synthetic data.

**Tool choices:** keep `src.build` as the pipeline; a data manifest (sha256, row counts) instead of DVC because the data cannot be shared; hand-written schema checks; TOML configs; MLflow tracking on local SQLite; no Docker and no cloud on Bosch (the Windows setup and the image size make it poor value; week 14 and 16 do it on Backblaze).

**Quality gates:** parity tests (feature, score, API against batch); an as-of test (adding parts that start later never changes a score); train-only fitting; the test-split guard from section 3; reproducibility (same config twice gives the same hashes and predictions within 1e-6, with fixed threads); metric regression on synthetic data; input validation; and a public-repo check that no data or model file is tracked. CI never sees real data.

**What you must do yourself:** `uv add` for MLflow, FastAPI, pydantic and uvicorn (editing `pyproject.toml` is blocked for me), and any Docker step.

## 7. What counts as a working model, and when to stop

- **Deliverable:** Model S and the bundle that serves it, the pre-registered operating rules, a model card that states the prevalence per period, the prediction moment, that test was viewed, the intervals (part and time-block), the fold spread, calibration, performance by slice (route, categorical value, neither), and the limits (anonymized, 2016 Kaggle data, not deployed).
- **Honest expectation (guess, not measured):** Model S about PR-AUC 0.02 to 0.03, MCC 0.09 to 0.13, cost 87% to 92% on test. About 75% to 80% of failures carry no part-level signal we have found. Model N on valid reaches PR-AUC about 0.2 and cost about 54%, which is why it is a benchmark and not a model.
- **Stop adding to S** when two consecutive candidates fail the keep rule, when 20 tuning trials fail to beat one standard error, or when the fold spread is larger than the gain of every remaining candidate. The foundation-model comparison is the last candidate family.
- If S stays near MCC 0.1, say so: the main deliverables are then the validation report (inflation measured under each split, the copy leak found and explained), the product, and the foundation-model finding.

## 8. What stays yours

Theory and practice items in the plan, including the leakage lab (suggested: use the copy finding as your detected leak) and the toy correlated-features demo; all interview answers and the mock interview; the Checkpoint 1 ratings; the manager item; the Backblaze download; updating the Google Sheet (this roadmap and the revised weeks make the sheet stale: the sheet's weeks 6 to 8 and 11 to 15 need the same changes); `exercises/*/work/`; whether to make a Kaggle late submission (optional, an external check only, never used for choices); and the decision to present Model N at all.

## 9. Uncertainties

- The copy finding comes from the advisor's probes, not rebuilt in repo code yet (WP3 does that). The "rework log" reading is unproven.
- Valid numbers are probe-quality; expect about 0.006 PR-AUC noise. Test expectations are extrapolated.
- Leaderboard MCC of about 0.5 and "magic feature" history are from memory.
- Kumo's limits on rows and tables, speed on this machine and the download size are not yet known.
- MLflow and FastAPI sizes, and whether the Linux XGBoost wheel pulls a large GPU library (relevant only to Docker), are unverified.

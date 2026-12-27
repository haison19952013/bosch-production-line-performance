# ML production experience plan: 24 weeks

**Goal:** close the production-ML experience gap that the VMO interview exposed (classification, XGBoost, feature engineering, feature importance, severe class imbalance), and land an Applied ML or AI Engineer role at an industrial or engineering company in Ho Chi Minh City.

**Source:** this file is a static copy of the Google Sheet "ML production experience plan: 24-week tracker", exported on 10 Dec 2026. Track status, hours and ratings in the sheet. If you change the plan in the sheet, this copy goes stale.

**Revised 20 Dec 2026 (this copy only; the sheet needs the same changes):** Project 1 from week 6, the overlapping parts of Phase 2 (weeks 11, 12, 13 and 15) and section 10 were rewritten after two advisor reviews. The two targets are now explicit: (1) build ML engineering skills by making Bosch an end-to-end product with MLOps components, and (2) get the best honest model. The reasons, subtasks, hours and test rules are in [roadmap.md](roadmap.md); the subtasks sit inside the weeks (6 to 8, and the added weeks 8b, 8c and 8d). Weeks 1 to 5 and everything after week 16 are unchanged.

**Assumptions (from the sheet's Summary tab; change them there):**
- Plan start: Thursday 10 Dec 2026 (week 1, restarted from 26 Oct 2026). Week 24 starts 20 May 2027.
- 8 planned hours a week, 192 in total, 64 per phase.
- Self-test pass mark: 4 on a 1 to 5 scale.

**Weekly time split (8 h):** Theory 1 h, Practice 1.5 h, Project 4.5 h, Interview 1 h.

**Constraints that shape the plan:** poor network (avoid large downloads), no resignation before an offer, wedding and family plans, remote work from HCMC.

## Contents

1. [Diagnosis and priorities](#1-diagnosis-and-priorities)
2. [Skill gaps](#2-skill-gaps)
3. [Projects](#3-projects)
4. [Phases and checkpoints](#4-phases-and-checkpoints)
5. [Weekly plan, weeks 1 to 24](#5-weekly-plan)
6. [Parallel track at Akselos](#6-parallel-track-at-akselos)
7. [Interview self-test](#7-interview-self-test)
8. [Datasets](#8-datasets)
9. [Target companies](#9-target-companies)
10. [Optional investigations](#10-optional-investigations)

---

## 1. Diagnosis and priorities

| Item | Detail |
|---|---|
| Practice gap | Classical ML practice: imbalance, XGBoost, features, metrics, validation. Fixable in about 8 weeks. |
| Experience gap | Production with real users, breaking data, late labels and KPIs. Only partly fixable alone; a job or a named-user rollout closes it. |
| CV risk | Every CV line must be defensible. Write "2% relative error on held-out data", not "98% accuracy". |
| Level | Realistic first landing: Applied ML or AI Engineer at industrial companies; ML Engineer after 1 to 2 years of shipped work. |

### Priorities

| Priority | Topics |
|---|---|
| **P0, learn now** | XGBoost/LightGBM end to end; imbalance and thresholds; metrics and calibration; validation and leakage; features and importance; error analysis; SQL; interview drills. |
| **P1, important** | PySpark; MLflow; serving; Docker and CI; drift, monitoring and retraining; production Python; noisy labels; sensor time-series features; ML system design. |
| **P2, later** | One cloud deployment with an Azure and AWS mapping; one Airflow or Prefect DAG; light coding-screen practice from week 12. |
| **P3, minimal** | See "Do not learn now". |

### Stack

- **Learn properly:** pandas, DuckDB, scikit-learn, XGBoost, LightGBM, SHAP, Optuna; SQL windows; PySpark in local mode; MLflow; FastAPI, Docker, GitHub Actions, pytest, ruff; GCP basics.
- **Know enough:** Airflow or Prefect (one DAG); Evidently or hand-written PSI; Azure ML and AWS SageMaker equivalents; Databricks only if a target employer uses it.
- **Skip:** Kubernetes, Kubeflow, feature stores, AutoML platforms, building your own MLOps platform.

### Do not learn now

Re-deriving algorithms; SVM kernels; new deep architectures or transformers; more GenAI, RAG or agent frameworks; Kubernetes; every cloud service; Kaggle leaderboard chasing; more certificates; downloads your network cannot handle.

### Interview frame

Clarify the goal and the cost of errors; check data and labels; baseline; metric; validation; improve; deploy; monitor. Answer aloud in about 3 minutes, record it, and compare against the frame.

Mock interviews are in weeks 8, 16 and 22. Use a peer or an AI interviewer, record each one, and note the questions where you stalled.

### Network rules

Start the Bosch numeric download before week 1 and the date file during weeks 1 to 3. Download Backblaze one quarter at a time, preferring older quarters, which are smaller. Convert every CSV to Parquet once and delete the raw file. Skip the Bosch categorical file unless everything else is finished. If the Bosch download is not done by the end of week 2, use the Scania fallback for weeks 1 to 4.

### Contingency

If two weeks are lost, cut week 19 and the depth of week 12, not the P0 weeks.

---

## 2. Skill gaps

"Now" and "Target" are estimates; correct them in the sheet. Gap counts level steps to close (Beginner, Basic, Intermediate, Strong). Re-rate yourself at weeks 8, 16 and 24.

| Skill | Now | Target | Gap | Priority | Why it matters | How to close |
|---|---|---|---|---|---|---|
| XGBoost/LightGBM classification | Basic | Strong | 2 | P0 | The interview topic and daily applied work | Project 1, controlled experiments |
| Severe imbalance, thresholds, cost-sensitive | Basic | Strong | 2 | P0 | Real positives are rare | Projects 1 and 2, weeks 4 to 5 and 10 to 11 |
| Metric choice (PR-AUC, precision@k, lift) | Intermediate | Strong | 1 | P0 | Decides if a model is useful | Every project, written rationale |
| Calibration | Beginner | Intermediate | 2 | P0 | Scores become decisions | Week 4 |
| Validation design, leakage (group, temporal) | Intermediate | Strong | 1 | P0 | Where real models fail | Week 6 leakage lab |
| Tabular feature engineering | Basic | Strong | 2 | P0 | Often beats model choice | Weeks 3 to 5 |
| Feature selection, importance (permutation, SHAP) | Basic | Intermediate | 1 | P0 | Trust and debugging | Week 7 |
| EDA and cleaning on messy data | Intermediate | Strong | 1 | P0 | Most of real work | Project 1 |
| Noisy or delayed labels | Beginner | Intermediate | 2 | P1 | Failure labels in the fleet data are delayed and censored | Project 2, label construction |
| Data and concept drift | Basic | Intermediate | 1 | P1 | Models decay | Project 2 |
| SQL at scale (windows, joins) | Intermediate | Strong | 1 | P0 | Every data role tests it | Weekly 30-minute drills |
| PySpark | Basic | Intermediate | 1 | P1 | Daily tool at big employers | Project 2, weeks 9 to 10 |
| Pipelines and ETL | Basic | Intermediate | 1 | P1 | Models depend on them | Project 2 |
| Tracking and registry (MLflow) | Beginner | Intermediate | 2 | P1 | Reproducibility | Week 11 |
| Serving (batch vs online) | Intermediate | Strong | 1 | P1 | You already use FastAPI | Week 13 |
| Docker, CI basics | Basic | Intermediate | 1 | P1 | Team expectation | Week 14 |
| Monitoring and retraining | Beginner | Intermediate | 2 | P1 | The production story | Weeks 15 to 16 |
| One cloud, mapped to others | Basic | Intermediate | 1 | P2 | Be useful, not expert | Week 16 |
| Production Python (tests, structure) | Intermediate | Strong | 1 | P1 | Code review survival | Week 12 |
| ML system design | Basic | Intermediate | 1 | P1 | Senior-ish interviews | Four design drills |
| Scientific ML, neural networks | Strong | Strong | 0 | P3 | Already your edge | Maintain only |
| GenAI and agents | Intermediate | Intermediate | 0 | P3 | Not your gap | Maintain only |

---

## 3. Projects

### Project 1 (weeks 1 to 8): Bosch production line failure prediction

- **Problem:** predict which parts will fail the final quality check from measurements taken along the production line, and find which stations and measurements matter.
- **Data:** Kaggle Bosch Production Line Performance: about 1.18 million training parts, about 0.58% failing, with 968 numeric, 2,140 categorical and 1,156 date features. Start with the numeric file and add the date file. Each table is about 2.8 GB uncompressed and mostly empty cells.
- **Why realistic:** severe imbalance, thousands of sparse anonymized features organized by line and station, a time order, and a real trade-off between missed failures and extra inspection. Bosch is also one of your target employers.
- **ML formulation:** binary classification, failure = 1. Time-ordered split with a later holdout, evaluated on unsampled data. Threshold chosen on validation by cost or by MCC and reported on test.
- **Baseline:** majority class, logistic regression on station-level summaries, and a default XGBoost.
- **Feature engineering:** counts of non-null measurements per line and station, simple summaries per station, which stations the part visited, first and last timestamps, time on the line and between stations. Columns chosen inside the training split only. (Weeks 3 to 5 found that only the route flag and the route counts help; revised: add the 18 multi-valued categorical columns, mainly `L3_S32_F3854`, with codes fitted on train.)
- **Model selection:** logistic regression, XGBoost and LightGBM, with class weights and downsampling compared, and Optuna on a time-based validation split. Revised: the working model is XGBoost on the route flag, route counts and categorical columns, selected on rolling time-ordered folds; Optuna and LightGBM are optional; a pretrained NVIDIA tabular foundation model (Kumo Tabular, then Kumo Relational) is compared against it in a time-boxed 5 hours.
- **Evaluation:** PR-AUC, MCC at the chosen threshold, recall at a fixed alert rate, expected cost, calibration, and bootstrap intervals (by part and by time block). Test was viewed for earlier reports, so the final number comes from one locked run of a pre-registered pipeline, next to the pooled fold estimate.
- **Error analysis:** by line, station path and time period. Read the worst misses. Check which stations stay important across time-based folds.
- **Deploy, monitor, retrain:** revised: built as an end-to-end product on one machine: a shared feature function, a train command that saves a versioned bundle, a batch scorer, a FastAPI service with a parity test, CI on synthetic data, a registry file with promote and rollback, drift and calibration monitoring, and a replay of the time order that compares retraining policies. Docker, cloud, Spark and the MLflow registry stay in Project 2.
- **Be able to explain:** why PR-AUC, MCC and recall at an alert rate; how sampling and selection leakage inflate scores; why time-ordered splits; how downsampling changes calibration; what importance shows and hides on correlated, anonymized features; how record copies under consecutive `Id`s inflate Kaggle-style scores and why they are not a production signal.
- **Honest limit:** features are anonymized, so you cannot reason about the physics, and the data comes from a 2016 competition that many people have worked on. The rigor of your validation is what stands out. Do not claim causes. Part-level signal covers only a minority of failures (about 20% to 25% found so far); say so.

### Project 2 (weeks 9 to 16): Backblaze fleet failure prediction and pipeline

- **Problem:** predict which drives will fail within 30 days from daily snapshots, and run it as a batch system with an API, a registry, drift monitoring and a retraining rule.
- **Data:** Backblaze Drive Stats: one row per drive per day. Start with one quarter (tens of millions of rows), then the next consecutive quarter for out-of-time testing and real drift. Older quarters are smaller downloads.
- **Why realistic:** very rare failures, column sets that change between quarters, drives that leave the data without failing, drives marked failed that later return to service, and a changing fleet.
- **ML formulation:** drive-day label: fails within the next 30 days. Drop days after a failure and days without 30 days of follow-up. Group by drive and split by time. Report precision at an alert budget.
- **Baseline:** a rule on one SMART counter, a logistic regression, and the fleet failure rate by drive model.
- **Feature engineering:** rolling windows per drive (last value, change, slope and count of increases over 7, 14 and 30 days), drive model and capacity, age from power-on hours, missingness by SMART column. Built in PySpark with a parity test against pandas.
- **Model selection:** XGBoost or LightGBM on downsampled negatives with corrected probabilities, champion and challenger in the MLflow registry.
- **Evaluation:** PR-AUC, precision and recall at an alert budget, drives caught per 100 alerts, warning lead time, results by drive model.
- **Error analysis:** by drive model, age and capacity. Sudden failures with no earlier warning. False alarms by model. Failure patterns that change between quarters.
- **Deploy, monitor, retrain:** daily batch job writing Parquet, FastAPI in Docker with top SHAP reasons per drive, CI, one cloud deployment (GCP, mapped to Azure and AWS). PSI or KS per feature, null rate per SMART column, delayed performance after 30 days. Monthly retraining, champion/challenger on the newest quarter, written rollback.
- **Be able to explain:** how labels and censoring were built; why negatives were downsampled and how probabilities were corrected; training-serving skew; how drift between quarters showed up; what you would do if performance dropped.
- **Honest limit:** these are storage drives, not factory machines. Present it as fleet predictive maintenance with the same methods. The failure flag follows Backblaze's definition.

### Project 3 (weeks 17 to 24): sensor failure prediction and anomaly detection

- **Problem:** warn before failure from sensor streams under an alert budget.
- **Data:** NASA C-MAPSS turbofan degradation data (four sets, different operating conditions and fault modes). Your Akselos anomaly work gets the same evaluation discipline.
- **Why realistic:** rare failures, group structure, alert budgets, shift between operating conditions.
- **ML formulation:** will fail within N cycles, which is imbalanced. Split by engine unit, never by row.
- **Baseline:** threshold rule on a health indicator.
- **Feature engineering:** rolling means, slopes, deviation from each engine's healthy baseline.
- **Model selection:** XGBoost vs a residual or isolation-forest detector, to learn when unsupervised is enough.
- **Evaluation:** PR-AUC, precision at a fixed alert budget, warning lead time.
- **Error analysis:** by operating condition and fault mode.
- **Deploy, monitor, retrain:** reuse the Project 2 template. Monitor sensor drift across the sets.
- **Be able to explain:** why group splits; why not an LSTM first; how the metric reflects what maintenance teams need.
- **Honest limit:** C-MAPSS is simulated data, so say so in the README.

---

## 4. Phases and checkpoints

| Phase | Weeks | Focus | Planned hours |
|---|---|---|---|
| 1: Manufacturing classification | 1 to 8 | Project 1 (Bosch): imbalance, XGBoost, features, leakage, importance, an end-to-end product core, a foundation-model comparison (revised 20 Dec: about 49 must-do hours plus an optional week 8d; weeks 8b to 8d were added and may stretch Project 1, so Phase 2 and 3 start later) | 64 |
| 2: Fleet pipeline and production | 9 to 16 | Project 2 (Backblaze): Spark, MLflow, serving, Docker, CI, drift, retraining, cloud | 64 |
| 3: Sensor/anomaly and interviews | 17 to 24 | Project 3 (C-MAPSS), Akselos evaluation and rollout proposal, system design, portfolio, applications | 64 |

| Checkpoint | Week | Pass condition |
|---|---|---|
| 1 | 8 | Answer the interview questions from your brief aloud, without notes. Every self-test question due by week 8 (questions 1 to 13) is rated at or above the pass mark of 4. |
| 2 | 16 | Deployed service with a monitoring report. Self-test questions 1 to 23 at or above the pass mark. |
| 3 | 24 | Decide whether to move, based on offers or the Akselos rollout answer. All 29 self-test questions at or above the pass mark. |

---

## 5. Weekly plan

**Status snapshot (10 Dec 2026):** the plan restarted today; week 1 is in progress and all other weeks are not started. Update the sheet, not this file.

Each week has the same shape: Theory (1 h), Practice (1.5 h), Project (4.5 h), Interview (1 h). Materials come from the sheet's Materials tab; a checked box means the sheet marks it Done.

### Phase 1: Manufacturing classification

#### Week 1 (starts 2026-12-10)

- **Theory:** Read about class imbalance and why precision-recall curves and the Matthews correlation coefficient describe rare-event performance better than ROC and accuracy. Read the Bosch data description: what a part, a line, a station and a feature name such as `L3_S36_F3939` mean.
- **Practice:** Convert `train_numeric.csv` to Parquet with DuckDB, keeping the `Id` and `Response` columns. Profile it: rows, the failure rate, the share of non-null cells per column, and the columns that are almost always empty. Start downloading `train_date` in the background.
- **Project:** Create the working dataset: keep all failed parts and a random 10% of passed parts for fast iteration, and keep an untouched full copy for evaluation. Record the sampling in `DECISIONS.md`. List the ways a model could leak: columns chosen on all the data, sampling before the split, time information mixed across the split, and order effects. Start the data dictionary organized by line and station.
- **Interview:** Answer aloud and record: "You have 1.2 million rows and 0.6% positives. What would you do?" Listen back and note which steps you skipped.
- **Deliverable:** Parquet dataset, sampling rule, data dictionary by line and station, profiling notebook, leakage-risk list.
- **Done when:** You can state the number of parts, the number of failures and the share of non-null cells in one sentence, and the leakage list has at least five items.
- **Resources:** Kaggle Bosch Production Line Performance data page; DuckDB documentation (CSV to Parquet); XGBoost documentation on missing values.
- **Materials:**
  - [x] Paper: [The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets (Saito and Rehmsmeier)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4349800). Read this first. It shows why ROC plots can look good on strongly imbalanced data while the precision-recall plot shows the real picture.
  - [x] Paper: [The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation (Chicco and Jurman)](https://bmcgenomics.biomedcentral.com/articles/10.1186/s12864-019-6413-7). Explains why MCC is high only when all four confusion-matrix cells are good, and why accuracy and F1 can mislead on imbalanced data.
  - [ ] Documentation: [scikit-learn: Metrics and scoring (precision, recall and F-measure section)](https://scikit-learn.org/stable/modules/model_evaluation.html#precision-recall-f-measure-metrics). Definitions of precision, recall and related metrics, with the functions that compute them.
  - [ ] Documentation: [scikit-learn: matthews_corrcoef](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.matthews_corrcoef.html). The function you will use to compute MCC.
  - [ ] Dataset: [Bosch Production Line Performance: data description](https://www.kaggle.com/c/bosch-production-line-performance/data). Defines the three files and the feature naming by line, station and feature number.
  - [ ] Paper: [Using Big Data to Enhance the Bosch Production Line Performance: A Kaggle Challenge](https://arxiv.org/html/1701.00705). Describes the feature counts and a timing feature based on time spent in the line. Read it after you build your own first features.
  - [ ] Blog: [Bosch Production Line Performance (NYC Data Science Academy)](https://nycdatascience.com/blog/student-works/15212/). Explains the 4 production segments and 52 stations, the file sizes, and how sparse the data is.
  - [ ] Dataset: [APS Failure at Scania Trucks (fallback dataset)](https://archive.ics.uci.edu/dataset/421/aps%2Bfailure%2Bat%2Bscania%2Btrucks). The fallback if the Bosch download is not finished by the end of week 2.

#### Week 2 (starts 2026-12-17)

- **Theory:** ROC-AUC vs PR-AUC at different prevalence, the Matthews correlation coefficient (MCC), recall at a fixed alert rate, and how to write an error-cost table (missed failure vs unnecessary extra inspection).
- **Practice:** Generate synthetic data at 50%, 5% and 0.6% prevalence, fit the same model, and plot ROC-AUC, PR-AUC and MCC for each to see which ones move.
- **Project:** Fit a majority-class baseline, a logistic regression on a few station-level summaries and a default XGBoost on the sampled data. Evaluate on a held-out split of the full, unsampled data. Report PR-AUC, MCC at the best threshold, recall at a fixed alert rate and the confusion matrix at one threshold. If the date file has arrived, use a time-ordered split.
- **Interview:** Answer aloud: "Why is accuracy a bad metric here?" Include the accuracy of predicting all passes (about 99.4%).
- **Deliverable:** Baseline notebook, one-page metric rationale.
- **Done when:** The rationale explains why PR-AUC, MCC and recall at an alert rate fit this problem, and the table shows three models evaluated on the same unsampled holdout.
- **Resources:** scikit-learn user guide: Metrics and scoring; `matthews_corrcoef` documentation.
- **Materials:**
  - [ ] Documentation: [scikit-learn: precision_recall_curve](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html). Precision and recall at every threshold. You use it to choose an operating point.
  - [ ] Documentation: [scikit-learn: average_precision_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html). Summarizes the precision-recall curve as one number. The page notes that it is not interpolated and differs from the trapezoidal area.
  - [ ] Documentation: [scikit-learn: Precision-Recall example](https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html). A runnable example that plots precision-recall curves.
  - [ ] Documentation: [scikit-learn: DummyClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html). Use it for the majority-class baseline.
  - [ ] Documentation: [IDA 2016 Challenge description (Scania cost metric)](https://people.dsv.su.se/~isak-kar/IDA2016Challenge.txt). A worked example of an error-cost table: a cost of 10 for an unnecessary check and 500 for a missed faulty truck.

#### Week 3 (starts 2026-12-24)

- **Theory:** How XGBoost builds trees: gradient and hessian, gain, regularization terms (lambda, alpha, gamma), `min_child_weight`, `max_depth`, and learning rate against `n_estimators`. How it treats missing values and sparse input.
- **Practice:** On a small public tabular dataset, change one hyperparameter at a time and plot validation PR-AUC and training time. Repeat each run with three seeds.
- **Project:** Build the first feature family: counts of non-null measurements per line and per station, and simple summaries (mean, min, max) per station. Choose columns using the training split only. Rerun the baseline and record what changed. Make sure `train_date` has finished downloading.
- **Interview:** Answer aloud: "Why XGBoost instead of a neural network on this data?"
- **Deliverable:** Experiment notebook with plots, first feature table, one-page explainer of the main hyperparameters.
- **Done when:** Without notes, you can explain what eight hyperparameters do and show a plot from your own runs for at least four of them.
- **Resources:** XGBoost documentation: Introduction to Boosted Trees, Parameters, Notes on Parameter Tuning.
- **Materials:**
  - [ ] Documentation: [XGBoost: Introduction to Boosted Trees](https://xgboost.readthedocs.io/en/stable/tutorials/model.html). How the trees, gain and regularization terms work. This is the theory for this week.
  - [ ] Documentation: [XGBoost: Notes on Parameter Tuning](https://xgboost.readthedocs.io/en/stable/tutorials/param_tuning.html). How to think about overfitting and the main parameters before you start your experiments.
  - [ ] Documentation: [XGBoost: Parameters](https://xgboost.readthedocs.io/en/stable/parameter.html). Reference for every hyperparameter, including the tree booster settings and `scale_pos_weight`.
  - [ ] Documentation: [XGBoost: Using the scikit-learn estimator interface](https://xgboost.readthedocs.io/en/stable/python/sklearn_estimator.html). How to use XGBoost inside scikit-learn pipelines and cross-validation.

#### Week 4 (starts 2026-12-31)

- **Theory:** Class weights, negative downsampling, SMOTE-style oversampling, threshold tuning, and probability calibration (Platt scaling, isotonic regression). What `scale_pos_weight` does to predicted probabilities.
- **Practice:** Compare class weights, downsampling, oversampling and threshold tuning on a synthetic 0.6% dataset with the same split and metric. Note why oversampling a million sparse rows is impractical.
- **Project:** Apply class weights, downsampling and threshold tuning to the Bosch model and compare PR-AUC and MCC. Plot reliability curves before and after calibration. Choose a threshold on a validation split, by cost or by maximizing MCC, and report it on a separate test split.
- **Interview:** Answer aloud: "Class weights or downsampling, and how does each change the predicted probabilities?"
- **Deliverable:** Comparison table, calibration plots, recommended approach. Ask your manager for a named user group and a date for an internal rollout.
- **Done when:** The table compares at least three methods on the same validation data, the threshold is chosen on validation and reported on test, and you can explain how downsampling changes calibration.
- **Resources:** scikit-learn user guide: Probability calibration; imbalanced-learn documentation for the sampling comparison.
- **Materials:**
  - [ ] Documentation: [scikit-learn: CalibratedClassifierCV](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html). Platt (sigmoid) and isotonic calibration.
  - [ ] Documentation: [scikit-learn: calibration_curve](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.calibration_curve.html). Computes the data for reliability curves.
  - [ ] Documentation: [scikit-learn: TunedThresholdClassifierCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TunedThresholdClassifierCV.html). Tunes the decision threshold with cross-validation for a metric you choose.
  - [ ] Documentation: [scikit-learn: compute_class_weight](https://scikit-learn.org/stable/modules/generated/sklearn.utils.class_weight.compute_class_weight.html). Computes class weights for imbalanced data.

#### Week 5 (starts 2027-01-07)

- **Theory:** Feature engineering for manufacturing flow data: station paths, time spent between stations, counts of measurements, time-of-production effects, and why features computed from neighboring parts can leak.
- **Practice:** SQL drill in DuckDB: compute each part's first and last timestamp and the time between stations with aggregation or window functions over the date table, and check the result against pandas on a sample.
- **Project:** Build timing and path features from `train_date`: first and last timestamp, total time on the line, time per line, and which stations the part visited (as a compact code). Add them to the model, test each feature family by ablation, and record the reason for each family in `DECISIONS.md`.
- **Interview:** Answer aloud: "How do you approach feature engineering on a new dataset with anonymized features?"
- **Deliverable:** Feature pipeline script, ablation table, rationale per feature family.
- **Done when:** One command rebuilds the feature table from the Parquet files, and the ablation table shows which feature families help and which do not.
- **Resources:** DuckDB documentation: aggregation and window functions. Read public Kaggle notebooks for this competition only after you have built your own features.
- **Materials:**
  - [ ] Documentation: [DuckDB: Window functions](https://duckdb.org/docs/stable/sql/functions/window_functions.html). Reference for the window functions behind lag, rolling and per-group features. It warns that window functions are memory-intensive.
  - [ ] Documentation: [scikit-learn: MissingIndicator](https://scikit-learn.org/stable/modules/generated/sklearn.impute.MissingIndicator.html). Creates missingness flags that you can add as features.

#### Week 6 (starts 2027-01-14)

*Revised 20 Dec 2026. Weeks 6 to 8 and the new weeks 8b to 8d carry the project work from [roadmap.md](roadmap.md) as numbered subtasks with hours. A week may take more than one calendar week; the dates are not strict. If extra weeks are used, Phase 2 and 3 start later by that many weeks (update the dates in the sheet).*

- **Theory:** Time-ordered validation, how leakage inflates scores, and why neighboring parts in time share information (production batches). The selection trap: choosing columns on all the data before splitting. Record copies under consecutive `Id`s (leakage risk 11) and why a random split lets a model use them.
- **Practice:** Leakage lab: choose the top 50 columns on the whole dataset, then validate, and measure how much the score rises compared with choosing inside the training split. Then add a deliberately leaked feature and detect it. Suggested: use the `Id`-neighbour copy finding as the leak you detect. (Yours.)
- **Project (about 16 h):**
  - [ ] **6.1 Rolling folds and the test guard (3 h).** `rolling_folds()` in `src/splits.py`: expanding window over train and valid, four evaluation blocks at the 40%, 55%, 70% and 85% quantiles of `t_min`, each 15% wide and unsampled; a training part counts only if its `t_max` is earlier than the block start minus one median part duration; same-start-time groups never straddle a boundary; a guard that raises if a test `Id` reaches a fitting or selection function. Tests for each rule. Rescore the current working model on the folds as the new baseline table (per block and pooled).
  - [ ] **6.2 Categorical columns (2 h).** A `categorical_codes` build step: stream `train_categorical.csv` to Parquet once (keep `Id`), keep the 18 multi-valued columns, fit value codes on train only (rare values to missing). Add them to the working model and compare on the folds with the keep rule (pooled PR-AUC paired interval above 0, and no worse in 3 of 4 blocks). If `L3_S32_F3854` is the whole gain, keep only that column.
  - [ ] **6.3 Neighbour benchmark (3 h).** Build the test date summary into `src.build` (unlabelled Kaggle test parts, no labels). Id-gap features in three variants (labelled parts only, with the Kaggle test parts, strict), the Id-shuffle control, and the copy table (shared values, direction, timestamps after the earlier final check) rebuilt in repo code. Update leakage risk 11 with repo evidence. Label the model `dataset_conditional`; no selection decision rests on it.
  - [ ] **6.4 Validation report (4 h).** The working model and the neighbour benchmark under a random, a stratified, a time-ordered single-cut and a rolling split, with the inflation of each against the rolling estimate; the selection-leakage demonstration on Bosch (top 50 columns chosen on all data against inside train).
  - [ ] **6.5 Kaggle test submission file (4 h).** Added 20 Dec 2026 at your request. The Kaggle `test_*.csv` files have no labels; the competition wants a 0/1 `Response` per `Id`, scored by MCC (`sample_submission.csv`, 1,183,748 rows). Convert `test_numeric.csv` and `test_categorical.csv` to Parquet (build steps; the test date summary already exists). Build the route counts, route flag and categorical codes for the test parts with the same code as training (levels fitted on the training parts only). Fit the model on the train and valid parts only, so our own test split stays untouched for the one-shot test in week 8 (this makes the submission model provisional; regenerate it in week 8 with the final settings). Score with the odds correction. Write `data/submissions/submission_S.csv` with the theory rule p at least 10/510 (a second file with the MCC-best threshold from the rolling folds). Check the file against `sample_submission.csv` (same Ids in the same order, only 0 and 1). If you want it, also write `submission_N_dataset_conditional.csv` from the neighbour benchmark, named and documented as leakage-conditional; your decision whether to make or upload it. Kaggle's split interleaves the test parts in time with the training parts, so its score is comparable with a random split of our labelled data, not with the rolling folds; report an expected Kaggle MCC from a random split in 6.4. Uploading needs your Kaggle account (whether late submissions are still open is unverified) and is yours; the returned score is an external check and must never drive a model choice.
  - Start the first Backblaze quarter download in the background only after checking its size (poor network). Yours.
- **Interview:** Answer aloud: "How do you detect data leakage?" Use the lab as your example.
- **Deliverable:** Fold harness with tests, the categorical build step, the neighbour benchmark, and `docs/validation_report.md` with the score drop between random and time-ordered splits for both models and the selection-leakage demonstration; the Kaggle submission file(s) in `data/submissions/`.
- **Done when:** The report shows the same model under at least three split schemes (four here), with the difference quantified and the selection-leakage inflation measured; the model with `Id`-neighbour features inflates far more under a random split than the part-only model does, or the report says it did not; the submission file passes the format check against `sample_submission.csv`; the baseline table on the folds exists with the categorical columns kept or dropped by the keep rule.
- **Resources:** scikit-learn documentation: the cross-validation pitfalls section on data leakage, and `TimeSeriesSplit`.
- **Materials:**
  - [ ] Documentation: [scikit-learn: TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html). Time-ordered cross-validation splits, where each test set comes after its training set.
  - [ ] Documentation: [scikit-learn: StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html). Keeps each group on one side of the split while keeping class ratios similar.
  - [ ] Dataset: [Backblaze Drive Stats: hard drive test data](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data). Start the first quarter download this week. The page has the download links and notes on the schema.
  - [ ] Dataset: [Backblaze Drive_Stats on Hugging Face](https://huggingface.co/datasets/backblaze/Drive_Stats). A Parquet copy. Check whether its files are split by date before relying on it.

#### Week 7 (starts 2027-01-21)

- **Theory:** Gain and split importance, permutation importance, SHAP values, and why correlated features make each of them misleading.
- **Practice:** On a toy dataset with two correlated features, compute all three importances and show where they disagree.
- **Project (about 12 h):**
  - [ ] **7.1 Training regime (1.5 h).** On the working model, on the folds: 10% against 100% of passes, early stopping on an inner later-in-time slice of each fold's training part (learning rate 0.05), depth 3, 4 and 6; fixed row order, three seeds with subsampling, scores averaged. Pick the cheapest setting within one standard error of the best. Write down why the week 4 "more passes is worse" result appeared (answered 22 Dec 2026: it comes from the default XGBoost setting, with or without the 702 raw columns). Added 22 Dec 2026: also test the honest out-of-fold route failure rate as a feature with the chosen settings. It passed the keep rule in week 6 (+0.0077 pooled PR-AUC) without improving recall at 1% or 3% alerts.
  - [ ] **7.2 Operating point under drift (1.5 h).** Odds correction with and without a prior shift (mean prediction matched to the trailing failure rate known at scoring time, labels delayed by one median duration, with a unit test); the theory rule p at least 10/510 against a fixed alert budget (top 1% and 3% per batch). Choose the primary rule by worst-block cost and write it down before the final run.
  - [ ] **7.3 Importance and stability (4 h).** The three importances on the working model; how many of the top 20 features survive across the rolling folds; importance aggregated by line and station, with any neighbour features as their own non-station group; a short note for a process engineer on which stations stand out and what the data cannot say about cause. Written as a script report ([importance_stability.md](results/importance_stability.md)) and [station_note.md](station_note.md), not as a notebook; the toy demonstration stays your practice item.
  - [x] **7.4 Foundation-model comparison (5 h, time-boxed).** Done 26 Dec 2026, **no-go**: PR-AUC 0.1184 against 0.1116 for the XGBoost model, but worse in 2 of 4 blocks and no gain in recall at 3% alerts or in cost ([result](results/foundation_model.md)). Detailed plan and limits table in [foundation_model_plan.md](foundation_model_plan.md). NVIDIA Kumo Tabular on at most 100 columns chosen inside each fold's training part (the working model now has 767; context of at most 60,000 training rows, odds correction applied), scored on the same folds; optionally Kumo Relational. Survey first (limits, hardware, download size, speed on 1,000 rows) and stop there if scoring a block is impractical. Compare PR-AUC, recall at 1% and 3% alerts, cost under the chosen rule and calibration with the paired bootstrap; record wall time, hardware and download size. Write go or no-go in PROGRESS.md (see [roadmap.md](roadmap.md) section 5 and section 10 below).
  - [ ] **7.5 Detailed comparison of the XGBoost model and the NVIDIA model (added 26 Dec 2026).** One document, `docs/model_comparison.md`, that puts the registered XGBoost model and Kumo Tabular side by side, for a reader who knows neither. Written after 7.4 and its two extras (more columns, stations) are done, before the final test (8.3). **Draft written on 26 Dec 2026** for ML practitioners who do not know the project; the user's review is still missing. Points it could cover: how each model works, what each needs (data, columns, hardware, time), results per fold with intervals, calibration and alerts, which parts each one catches that the other misses, which stations each relies on, limits, and when to choose which.
  - [x] **7.6 Give model "S" a name that says what it is (added 26 Dec 2026, at the user's request).** Done 27 Dec 2026: `part_failure_xgb` in code and files, "the XGBoost model" in text. N is now the neighbour model, XGB-100 and Kumo-100 are XGBoost and Kumo with 100 columns. The old notes of the advisors in `docs/advisors/` keep the old names too. After 7.5 and before the final test (8.3), so that the final report, the model card and the case study use the new name from the start.
    - **Choose the name (user's decision).** Proposal: `part_failure_xgb` in code and files, "the XGBoost model" in running text. The names built on it need one too: N (the benchmark with neighbouring Ids), XGB-100 and Kumo-100.
    - **Change:** `config.json`, the folder below `models/`, the registry, the MLflow lists, comments and report texts in `src/` and `scripts/`, the tests, CLAUDE.md, and the documents a reader starts with (README, architecture, model comparison, validation report, roadmap).
    - **Do not change:** old entries in PROGRESS.md, closed weekly reviews and the names of files already sent to Kaggle. They are a record; one line at the top of PROGRESS.md explains that "S" is the old name.
    - **Done when:** a new model saved under the new name gives exactly the same predictions as `model_s/20261226-025711`, it is the model in use, rollback to an old model still works, all tests pass, and a search finds "S" only in the records listed above.
  - [x] **7.7 Improve the XGBoost model in three steps (added 26 Dec 2026, agreed with the user).** Done 27 Dec 2026: no step passes the rule, the XGBoost model is unchanged. After 7.5 and before the final test (8.3); the rename (7.6) can wait until the model is settled.
    1. **Fewer columns (done 26 Dec 2026: the XGBoost model keeps its columns, [result](results/fewer_columns.md)).** How many of the best columns does the model need: 25, 50, 100, 200, 400 or all? Seen in 7.4: 100 columns were slightly better than the 767 of the XGBoost model in 4 of 4 blocks.
    2. **New information (distance to the recent normal value: done 26 Dec 2026, the XGBoost model stays, [result](results/recent_normal.md); Isolation Forest scores: done 27 Dec 2026, the XGBoost model stays, [result](results/forest_scores.md); [which failures the XGBoost model misses](results/failure_groups.md); PCA per station is parked).** Two kinds of columns: how far a measurement is from its recent normal value (needs no results, so there is no waiting), and an anomaly score (Isolation Forest fitted on passes; PyOD only if this helps).
    3. **Significant samples (the user's idea; done 27 Dec 2026: the XGBoost model stays, [result](results/significant_samples.md)).** Passes added in rounds, half of them parts the model finds hard, half random; less weight for failures that look like noise (always scored low by models that never saw them, and not unusual). Each with a control: the same number of random passes, and less weight for random failures.
    - **Rule for every step, written before the run:** settings are chosen on the last 15% of each fold's training parts. The four test blocks are used once, for the chosen version. It replaces the version before it if (a) the 95% paired interval of pooled PR-AUC is above 0, (b) it is not worse in at least 3 of 4 blocks, and (c) recall at 3% alerts does not fall. Step 3 must also beat its control. For fewer columns, being as good is enough, because the model gets simpler: the interval may contain 0, but must not reach below -0.003.
    - **Warning:** the four blocks have been looked at many times, so small wins may be luck. The final test (8.3) decides.
- **Interview:** Answer aloud: "How do you determine feature importance, and what are its limits?"
- **Deliverable:** Interpretation notebook with the correlated-feature demonstration and a station-level importance summary; the regime and operating-rule decisions in PROGRESS.md; the foundation-model note.
- **Done when:** You can describe one case where built-in importance gave the wrong picture, and show how many of the top 20 features survive across folds; the regime and the operating rule are chosen on the folds and recorded; the foundation-model note answers the limits table one by one.
- **Resources:** SHAP documentation; scikit-learn documentation: Permutation feature importance.
- **Materials:**
  - [ ] Documentation: [scikit-learn: permutation_importance](https://scikit-learn.org/stable/modules/generated/sklearn.inspection.permutation_importance.html). Permutation importance computed on held-out data.
  - [ ] Documentation: [SHAP: An introduction to explainable AI with Shapley values](https://shap.readthedocs.io/en/latest/example_notebooks/overviews/An%20introduction%20to%20explainable%20AI%20with%20Shapley%20values.html). A hands-on introduction to SHAP values and the plots used to read them.

#### Week 8 (starts 2027-01-28)

- **Theory:** Hyperparameter search with early stopping on large imbalanced data, bootstrap confidence intervals, and reading learning curves.
- **Practice:** Write a bootstrap that resamples parts (or blocks of time) and returns an interval for PR-AUC and MCC.
- **Project (about 9 h):**
  - [x] **8.1 Sampling and tuning (done 24 Dec 2026).** Your choice instead of the optional extras: 18 ways of handling the class imbalance with imbalanced-learn ([sampling_methods.md](results/sampling_methods.md)) and a 40-trial `BayesSearchCV` search with scikit-optimize ([bayes_search.md](results/bayes_search.md)). The setting found replaces that of the XGBoost model. LightGBM was not tried.
  - [x] **8.2 Error analysis (done 24 Dec 2026, [error_analysis.md](results/error_analysis.md)).** By line, station path, categorical value and time block; read the 20 worst misses and the 20 most confident false alarms; performance by slice (flagged route, categorical value, neither).
  - [x] **8.3 Final fit and the one-shot test (2.5 h).** Only after 7.4 has a go or no-go. Write `docs/final_evaluation_protocol.md` (commit hash, features, settings, tree count, calibration, operating rules, metrics, bootstrap) and commit it first. Fit on train plus valid (tree count: the median best iteration across folds times the data-size ratio). Run `scripts/experiments/final_test.py` once; it writes `docs/results/final_test.md` and refuses to run if the file exists. Report the pooled fold estimate and the test number side by side, with part and time-block bootstrap intervals and a cost sensitivity table (ratios 1:20, 1:50, 1:100).
    - **Done 27 Dec 2026 ([result](results/final_test.md)):** PR-AUC 0.0301 (0.0171 to 0.0517) at a failure rate of 0.407%, MCC 0.108, cost 90.9%. Retraining showed no gain. The user chose to test the model trained once and retrained at every batch, each with and without the S38 columns. [Protocol](final_evaluation_protocol.md) written, script rehearsed on the valid split ([rehearsal](results/final_test_rehearsal.md)). The user approved it before the one run. The first bullet's "train plus valid" is narrowed to parts whose result is known when the test period starts, and the tree count stays at 277.
  - [x] **8.3b Train the final model on all labelled parts (added 27 Dec 2026, the user's point).** Done 27 Dec 2026: `part_failure_xgb/20261227-082113` is in use, Kaggle files written ([report](results/kaggle_submission_v4.md)). Only after the final test. Until then the models, and the Kaggle files made with them, never used the locked test period: 236,616 parts with 964 failures. Same settings, 1,183,165 parts with 6,877 failures. Use it as the model in the product and for new Kaggle files. It has no honest score of its own; the final test describes the recipe. The Kaggle score is a rough outside check, because its parts lie between ours in time.
  - [ ] **8.4 Model card and case study (3 h).** Drafted 27 Dec 2026 ([model card](model_card.md), [case study](case_study.md)), waiting for the user's review. Model card: prevalence per period, prediction moment (the final check, not an early warning), that test was viewed earlier, intervals, fold spread, calibration, slices, limits (anonymized, 2016 Kaggle data, not deployed, about 75% to 80% of failures without a part-level signal). One-page case study whose headline is the validation story: what was leakage, what survived a time-ordered split, how much the random split inflated scores.
- **Interview:** Mock interview 1 (45 minutes): classification, imbalance, XGBoost, leakage. Run it with a peer or an AI interviewer, and record it.
- **Deliverable:** Model card, case study, locked final test report, and the model track of the repository. **Checkpoint 1.**
- **Done when:** You answer every self-test question due by week 8 aloud without notes, and your average rating is at or above the pass mark; the final test report was produced by one run of the pre-registered pipeline.
- **Resources:** Optuna documentation (pruning and early stopping); "Model Cards for Model Reporting" (Mitchell et al.) for the structure.
- **Materials:**
  - [ ] Documentation: [Optuna: Efficient optimization algorithms](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/003_efficient_optimization_algorithms.html). Covers samplers and pruners. Pruning automatically stops unpromising trials early.
  - [ ] Documentation: [scikit-learn: learning_curve](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.learning_curve.html). Computes learning curves to see whether more data would help.
  - The Model Cards paper has no verified link yet.

#### Week 8b (added 20 Dec 2026): product core, part 1

Project 1 continues. Theory, practice and interview hours go to the project if you prefer. The product serves the model chosen in week 8, so it comes after it. Design and tool choices: [roadmap.md](roadmap.md) section 6 and [advisors/mlops.md](advisors/mlops.md).

- **Theory (1 h):** Training-serving skew and how to prevent it. Read the rules on the first pipeline and on skew in Google's Rules of Machine Learning (linked in week 13).
- **Project (about 11 h):**
  - [x] **8b.1 Shared feature function (done 25 Dec 2026, [src/features/featurize.py](../src/features/featurize.py)).** `build_features(parts, spec)` (no `context`: only the neighbour model would need it) for the working model: route counts per station, the route flag, the categorical codes and any kept columns, as a pure function of the part's own rows. The existing build scripts call it in batches. Parity test: for 2,000 random Ids (including failures and the flagged route) the output equals the columns in `station_counts.parquet` and `load_features()` exactly, and existing experiment numbers do not change.
  - [x] **8b.2 Train command and bundle (done 25 Dec 2026, [src/train.py](../src/train.py), [src/model/bundle.py](../src/model/bundle.py)).** `python src/train.py`, with its settings in `config.json` (run by path, not with `python -m`; no CLI package for now) writes a bundle: `model.ubj` (XGBoost native format, not pickle), the frozen feature spec fitted on the training window only, calibration parameters, the operating rule, and metadata (commit and dirty flag, config hash, data manifest hash, training-Id hash, seeds, library versions, `uv.lock` hash, training window, prevalence, `legitimacy_class`). Add `data_manifest.json` (sha256 and row counts per Parquet file). Two runs of one config give the same hashes and predictions within 1e-6 (fix the thread count in the test); a release build from a dirty tree is refused without `--allow-dirty`.
  - [x] **8b.3 Batch scorer and input validation (done 25 Dec 2026, [src/score.py](../src/score.py), [src/features/parts.py](../src/features/parts.py); no timestamp check, because the XGBoost model uses no timestamps).** `python src/score.py` over Parquet, chunked, writes score, flag, rule and model version; the recent failure rate is an input, and without it the scorer uses 1.96% without the shift and says so in the output; hand-written schema checks (column names, unique Id, finite values, `t_max` not before `t_min`) reject a malformed batch with a clear message. Scoring valid with the bundle reproduces the experiment script's PR-AUC exactly.
- **Interview:** Answer aloud: "How do you prevent training-serving skew?"
- **Deliverable:** Feature function with a parity test, train command with a bundle, batch scorer with validation.
- **Done when:** A fresh clone, the documented commands and the local data rebuild the features, train the bundle and score a batch, and the parity and reproducibility tests pass.

#### Week 8c (added 20 Dec 2026): product core, part 2

- **Theory (1 h):** What a CI pipeline for an ML repository runs, and testing without the data (a public repository cannot hold it).
- **Project (about 9 h):**
  - [x] **8c.1 Synthetic data and CI (done 26 Dec 2026, [src/synthetic.py](../src/synthetic.py), [ci.yml](../.github/workflows/ci.yml)).** `src/synthetic.py` makes Bosch-shaped data (the real column naming, sparse, a planted "visits S32, skips S33" route, timestamps). A GitHub Actions workflow on every push: set up uv with the cache, `uv sync --frozen`, ruff check and format check, pytest, an end-to-end smoke test (synthetic data, train, score), and a check that no `.parquet`, data CSV, model or `mlruns.db` file is tracked. Tests that need the real data are marked and skipped in CI.
  - [x] **8c.2 FastAPI service (done 26 Dec 2026, [src/api.py](../src/api.py)).** `/health`, `/v1/model` and `/v1/score`; loads the registered bundle at startup; pydantic validation (bad input gives a 422 naming the fields); returns the calibrated probability, the flag and rule, the top three stations (XGBoost `pred_contribs` summed per station), the model version and which model ran. Parity test: API and batch scores identical for 200 real parts (local) and for synthetic parts (CI, with `TestClient`). Record p50 and p95 latency for 1 and 100 parts. Alert budgets ("top 1%") only work per batch, not for one part online; say so in the API notes.
  - [x] **8c.3 Architecture note (done 26 Dec 2026, [architecture.md](architecture.md)).** `docs/architecture.md`: diagram, prediction moment (the part has reached the final check), the request and response contract, what is not covered.
  - You add the dependencies with `uv add` (FastAPI, pydantic, uvicorn; `--dev` for httpx if used); editing `pyproject.toml` is blocked for Claude.
- **Interview:** Answer aloud: "What does your CI run for an ML repo?" and "How would you serve this model, and how do you handle bad input?"
- **Deliverable:** Green CI on a push, a service with a parity test, the architecture note.
- **Done when:** CI finishes green in under 3 minutes without real data; the API returns the same score as the batch scorer for 200 sampled parts; the service answers `/health` after a restart.

#### Week 8d (added 20 Dec 2026): full product, only if time

*8d.4 (neighbour model in the service, runbook) was removed on 26 Dec 2026: the neighbour model uses the order of `Id`, so it can never be part of the real model. The commands to promote and roll back are in [architecture.md](architecture.md); a runbook that somebody else follows comes in week 16.*

Skip or shorten this week if time is short. Parts not done here are done at the original cost in Phase 2 (weeks 11 and 15). Design: [advisors/mlops.md](advisors/mlops.md) sections 4 to 6.

- **Project (about 14 h):**
  - [x] **8d.1 Tracking and registry (4 h).** MLflow tracking on a local SQLite store (`sqlite:///mlruns.db`, git-ignored) in the train command and the fold runner; a `models/registry.json` with champion and challenger and `promote` and `rollback` commands (gate: the challenger beats the champion under the agreed fold rule and calibration observed-over-expected is within a band). A promoted bundle is served after a restart; rollback restores the previous one in one command. **Registry done 26 Dec 2026** (`src/registry.py`), with another gate: it stops broken models only, because asking a new model to win first cost about 4 points in the replay ([promotion_check.md](results/promotion_check.md)). Tracking done the same day (`src/model/tracking.py`): `src/train.py` and `scripts/experiments/fold_run.py` add runs to `mlruns.db`, `src/runs.py` shows them. Older fold experiments were not changed.
  - [x] **8d.2 Monitoring library (4 h).** `src/monitor.py`: PSI with quantile bins from training, KS statistic as an effect size, per-station fill rates, route-flag and unseen-path rates, score and alert-rate drift, observed-over-expected calibration, windowed recall at the alert budget (windows sized by failure count, at least 100 failures). A reference profile written at training time. Detectors fire on injected drift (drop every `L3_S33` measurement in a window; shift a `L1_S24` column by one standard deviation) and stay quiet on a held-out slice of the training period. **Done 26 Dec 2026**, with one part not met: the loss of S33 is always found and real batches stay quiet (38 of 40), but a shift of one standard deviation in one S24 column cannot be told from normal changes ([monitoring_check.md](results/monitoring_check.md)).
  - [x] **8d.3 Replay simulation (6 h).** Stream parts in time order with delayed labels; compare never retraining, scheduled retraining and trigger-based retraining (a challenger is promoted only if it passes the registry gate on the latest labelled window, decided before the next window is seen). Use only the train and valid periods until the final test has been run. Report per-window drift, alert rate, calibration and recall with intervals, and cumulative cost per policy. Expect triggers to fire mostly on base-rate shift and gains from retraining to be within noise; that is a valid result. **Done 26 Dec 2026** ([replay.md](results/replay.md)): retraining at every batch costs least (75.0% against 84.4% for never), triggers do about as well (75.2%) thanks to one warning, and the gate costs about 4 points.
- **Interview:** Answer aloud: "How do you decide to ship a new model, and how do you roll back?" and "Performance dropped after deployment. What do you do?"
- **Deliverable:** Tracking, registry with rollback, monitoring library, a replay report.
- **Done when:** The replay report shows per-window drift and cumulative cost for three policies, and the detectors fire on injected drift.

### Phase 2: Fleet pipeline and production

#### Week 9 (starts 2027-02-04)

- **Theory:** Spark execution model: partitions, narrow and wide transformations, shuffles, lazy evaluation, and reading the Spark UI. How many daily files differ from one big file.
- **Practice:** Run PySpark in local mode. Practice select, filter, groupBy, joins and window functions on the 2023 Medicare file you already downloaded, as practice data only, while Backblaze finishes downloading.
- **Project:** Load the first Backblaze quarter: read the daily CSV files, unify the column set across days, write partitioned Parquet, and delete the zip afterwards. Count rows, drives and failures per day, and compare with a DuckDB query on one week.
- **Interview:** Answer aloud: "How would you build this pipeline in Spark, and where would it be slow?"
- **Deliverable:** Spark ingestion job that writes partitioned Parquet, and a data quality report.
- **Done when:** Row counts per day match between Spark and DuckDB for one week, and the report lists drives that appear, vanish or are marked failed more than once.
- **Resources:** Apache Spark documentation: Quick Start, SQL Programming Guide, Performance Tuning; Backblaze Drive Stats page (column list and schema notes).
- **Materials:**
  - [ ] Blog: [Querying a Decade of Drive Stats Data (Backblaze)](https://www.backblaze.com/blog/querying-a-decade-of-drive-stats-data/). Backblaze's own walkthrough of querying the data at scale. It also notes spurious failures, where a drive is marked failed and later returns to service.
  - [ ] Documentation: [Apache Spark: Performance Tuning](https://spark.apache.org/docs/latest/sql-performance-tuning). Covers partitions, broadcast joins and adaptive query execution, which are this week's concepts.

#### Week 10 (starts 2027-02-11)

- **Theory:** Window features per entity, label construction with a future horizon, right-censoring (rows without enough follow-up days), and data skew.
- **Practice:** Write one per-drive window query two ways and compare runtime and shuffle size in the Spark UI.
- **Project:** Build the labels: a drive-day is positive if the drive fails within the next 30 days. Drop days after a failure, and drop days without 30 days of follow-up in the data window. Build rolling features per drive over the previous 7, 14 and 30 days. Write a parity test against pandas on a sample of drives.
- **Interview:** Spark question set: repartition vs coalesce, broadcast joins, why groupBy can be slow.
- **Deliverable:** Spark label and feature job and a passing parity test.
- **Done when:** The parity test passes, a test shows that no feature uses data from after the prediction day, and the positive rate is reported per month.
- **Resources:** Apache Spark documentation: window functions, Performance Tuning.
- **Materials:**
  - [ ] Documentation: [Apache Spark: Performance Tuning (skew and shuffle partitions)](https://spark.apache.org/docs/latest/sql-performance-tuning). Read the sections on shuffle partitions and on skewed joins.

#### Week 11 (starts 2027-02-18)

- **Theory:** Experiment tracking, model registry and reproducibility. Training on downsampled negatives: why it changes calibration and how to correct it.
- **Practice:** Revised 20 Dec 2026: MLflow tracking (three runs compared in the UI) is done on Bosch (week 8d), so spend this on the MLflow Model Registry: aliases, promotion and rollback by alias, and a fresh-clone reproduction. Download the second Backblaze quarter in the background.
- **Project:** Train XGBoost on a time-ordered split (earlier weeks train, later weeks validate) with negatives downsampled and probabilities corrected. Compare it with a logistic baseline and a rule on one SMART counter, for example reallocated sectors (check the column list). Reuse the Bosch config-driven train command and bundle pattern, replace the Bosch `registry.json` with the MLflow Model Registry, and register the best model.
- **Interview:** Answer aloud: "How do you version models and data?"
- **Deliverable:** Reproducible training pipeline with MLflow tracking, baselines and a registered model.
- **Done when:** A fresh clone plus one command reproduces the registered model's metrics within noise, and the report shows PR-AUC and drives caught per 100 alerts for the model and both baselines.
- **Resources:** MLflow documentation: Tracking, Model Registry; XGBoost documentation: Python package.
- **Materials:**
  - [ ] Documentation: [MLflow documentation](https://mlflow.org/docs/latest/index.html). Entry point to Tracking and the Model Registry, the two parts you use this week.

#### Week 12 (starts 2027-02-25)

- **Theory:** Testing data and ML code: schema checks, leakage guards, metric regression tests.
- **Practice:** Write pytest tests for the feature functions and the metric code, using small fixture tables.
- **Project:** Revised 20 Dec 2026: the package layout, ruff and the Bosch test gates (parity, as-of leakage, reproducibility, metric regression) already exist, so reuse them and focus on what Backblaze adds: tests for schema (columns missing or renamed between quarters), for label censoring and for the 30-day follow-up rule. Add pre-commit if not yet done.
- **Interview:** Start applying: 2 to 3 roles a week from the Applications tab. Rewrite the CV so each ML bullet states what you did, the data, the metric and the result.
- **Deliverable:** Tested package, CV version 2.
- **Done when:** Tests run in under a minute locally, and every ML bullet on the CV names a metric and a validation scheme.
- **Resources:** pytest documentation; ruff documentation; pre-commit documentation.
- **Materials:** none with a verified link yet (pytest, ruff, pre-commit).

#### Week 13 (starts 2027-03-04)

- **Theory:** Batch vs online inference, training-serving skew, latency and freshness requirements, and what to cache.
- **Practice:** Build a small FastAPI endpoint with pydantic input validation and a health check.
- **Project:** Write a daily batch scoring job that reads the newest day's snapshot, builds features (in PySpark, with a parity test against pandas) and writes scores to Parquet, and an API that returns one drive's score and top three SHAP reasons from the registered model. Revised 20 Dec 2026: start from the Bosch API and batch-scorer skeleton and its parity test; the freed time goes to the Spark job and the SHAP reasons.
- **Interview:** Answer aloud: "Would you serve this model in batch or online, and why?"
- **Deliverable:** Batch scoring job and API serving the registered model.
- **Done when:** The API returns the same score as the batch job for ten sampled drives.
- **Resources:** FastAPI documentation; pydantic documentation; MLflow documentation: Models.
- **Materials:**
  - [ ] Documentation: [FastAPI: First Steps](https://fastapi.tiangolo.com/tutorial/first-steps/). A minimal app with automatic interactive documentation.
  - [ ] Documentation: [Rules of Machine Learning: Best Practices for ML Engineering (Google)](https://developers.google.com/machine-learning/guides/rules-of-ml/). Covers your first pipeline, features and training-serving skew. Read the rules on the first pipeline and on skew.

#### Week 14 (starts 2027-03-11)

- **Theory:** Docker image layers and caching, small images, pinned environments, and what a CI pipeline for an ML repository runs.
- **Practice:** Containerize the API with a multi-stage build. Rebuild after a code change and confirm the cache is used.
- **Project:** Write the Dockerfile and a GitHub Actions workflow that runs lint, tests and the image build on every push.
- **Interview:** System design 1 (30 minutes on paper): fleet failure prediction and replacement planning for a storage provider. Cover data, labels, model, alert budget, serving, monitoring and the operations team's feedback.
- **Deliverable:** Container image build and a passing CI workflow.
- **Done when:** A push triggers CI that finishes green, and the container starts and answers a request.
- **Resources:** Docker documentation: Building best practices; GitHub Actions documentation.
- **Materials:**
  - [ ] Documentation: [Docker: Building best practices](https://docs.docker.com/build/building/best-practices/). Multi-stage builds, minimal base images and how the build cache works.
  - GitHub Actions has no verified link yet.

#### Week 15 (starts 2027-03-18)

- **Theory:** Data drift and concept drift, PSI and KS tests, null-rate monitoring when the column set changes between periods, and monitoring when true outcomes arrive 30 days late.
- **Practice:** Compute PSI and KS for each feature between two samples on data where you inject a known shift, and check the thresholds you chose.
- **Project:** Build a monitoring job that compares each scoring batch with the training data and reports feature drift, score drift and null rates per SMART column. Run it on the second quarter, which has real fleet and schema changes, and note what drifted. Revised 20 Dec 2026: reuse the Bosch monitoring library and replay (week 8d: PSI, KS effect sizes, fill rates, observed over expected calibration, retraining-policy comparison) and spend the time on the real quarter-to-quarter drift and on 30-day delayed performance.
- **Interview:** Answer aloud: "Model performance dropped after deployment. What do you do?"
- **Deliverable:** Monitoring job and a drift report on the second quarter.
- **Done when:** The report names the features and drive models that drifted between the quarters, and the job stays quiet on a held-out slice of the training quarter.
- **Resources:** Evidently documentation (data drift presets), or the PSI definition if you write it yourself.
- **Materials:**
  - [ ] Documentation: [Evidently: Data Drift preset](https://docs.evidentlyai.com/metrics/preset_data_drift). Shows how drift is detected per column and for the whole dataset, and lists methods such as PSI.

#### Week 16 (starts 2027-03-25)

- **Theory:** Retraining triggers, champion and challenger comparison, rollback, and mapping your GCP deployment to Azure and AWS equivalents.
- **Practice:** Set a billing alert first. Then walk through deploying a container to Cloud Run with artifacts in cloud storage, and write the Azure and AWS equivalent of each service.
- **Project:** Deploy the API to a cloud service. Evaluate the champion on the second quarter, train a challenger on recent data, and write the promotion check and the retraining trigger rule. Write a short runbook for rollback.
- **Interview:** Mock interview 2 (45 minutes): Spark, deployment, monitoring, retraining.
- **Deliverable:** Deployed service, runbook, cloud mapping table. **Checkpoint 2.**
- **Done when:** Someone who did not write the code can follow the runbook to roll back, and you answer every self-test question due by week 16 without notes.
- **Resources:** Google Cloud documentation: Cloud Run quickstart; Azure Container Apps and AWS App Runner overviews.
- **Materials:**
  - [ ] Documentation: [Google Cloud: Quickstart, deploy to Cloud Run](https://docs.cloud.google.com/run/docs/quickstarts/deploy-container). Deploy a container, and see the cleanup steps that avoid extra charges. Set a billing alert first.

### Phase 3: Sensor/anomaly and interviews

#### Week 17 (starts 2027-04-01)

- **Theory:** Features from sensor time series: rolling statistics, slopes, deviation from a healthy baseline, and why operating conditions matter.
- **Practice:** Compute rolling features for one C-MAPSS engine and plot them against cycles to failure.
- **Project:** Download the C-MAPSS data and read its readme. Frame the task as "fails within N cycles". Build a threshold baseline on a health indicator.
- **Interview:** Answer aloud: "How does leakage happen with time-series data?"
- **Deliverable:** Problem framing document, dataset loader, threshold baseline.
- **Done when:** The framing document states N, the alert budget, and the split rule (by engine unit).
- **Resources:** NASA Prognostics Data Repository: turbofan data set and readme; PHM Society data page.
- **Materials:**
  - [ ] Dataset: [NASA C-MAPSS turbofan data (PHM Society page)](https://data.phmsociety.org/nasa/). Download page for the simulated run-to-failure data.
  - [ ] Dataset: [NASA data portal: C-MAPSS Jet Engine Simulated Data](https://data.nasa.gov/Aerospace/CMAPSS-Jet-Engine-Simulated-Data/ff5v-kuh6). Alternative source with the dataset description.

#### Week 18 (starts 2027-04-08)

- **Theory:** Group validation by unit, alert-budget metrics, and warning lead time.
- **Practice:** Write a function that computes precision at a fixed number of alerts per period and median warning lead time.
- **Project:** Train XGBoost on the rolling features with a split by engine unit. Compare it with the threshold baseline on PR-AUC, precision at the alert budget and lead time.
- **Interview:** Answer aloud: "Why not start with an LSTM?"
- **Deliverable:** Model comparison table.
- **Done when:** The table includes the baseline, XGBoost and the lead-time metric, all on engine-grouped splits.
- **Resources:** XGBoost documentation: Python package; scikit-learn documentation: GroupKFold.
- **Materials:**
  - [ ] Documentation: [scikit-learn: GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html). Keeps all rows of one group, such as one engine, on one side of the split.

#### Week 19 (starts 2027-04-15)

- **Theory:** Anomaly detection without labels: residuals from a model of healthy behavior, isolation forest, and when a supervised model is not an option.
- **Practice:** Implement a residual-based detector: fit on healthy early cycles and score later cycles by reconstruction error.
- **Project:** Compare the detector with XGBoost on the same split. Test distribution shift by training on one C-MAPSS subset and evaluating on another with different operating conditions.
- **Interview:** System design 2 (30 minutes): predictive maintenance alerts for a fleet of machines.
- **Deliverable:** Shift analysis comparing the supervised and anomaly approaches.
- **Done when:** You can say which approach degrades more under shift and give the numbers.
- **Resources:** scikit-learn documentation: Novelty and outlier detection.
- **Materials:**
  - [ ] Documentation: [scikit-learn: IsolationForest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html). An unsupervised anomaly detector that you can compare with the supervised model.

#### Week 20 (starts 2027-04-22)

- **Theory:** How to write an evaluation report for a non-ML reader: question, data, metric, validation, result, risk.
- **Practice:** Write the report template once, with headings and one filled example from Project 3.
- **Project:** Apply the same evaluation discipline to your Akselos anomaly detection work: imbalance handling, time-aware validation, importance analysis. Keep company data out of public repositories.
- **Interview:** Build a story bank: write three stories (a model failure, a disagreement, a result with impact) in situation, action, result form.
- **Deliverable:** One-page internal evaluation report for the Akselos work.
- **Done when:** Your manager or a colleague has read the report and given feedback.
- **Resources:** Your own Project 1 model card as the template.
- **Materials:** none yet.

#### Week 21 (starts 2027-04-29)

- **Theory:** What to reuse across projects: repository template, CI, MLflow setup, monitoring job.
- **Practice:** Copy the Project 2 template into a new repository and replace the data and model modules.
- **Project:** Package Project 3 with the template. Add drift monitoring on sensor features across operating conditions.
- **Interview:** System design 3 (30 minutes): a sensor anomaly pipeline from sensor to alert.
- **Deliverable:** Project 3 repository, case study.
- **Done when:** CI is green on Project 3, and the README explains the problem, result and limits in under one page.
- **Resources:** The Project 2 repository.
- **Materials:** none yet.

#### Week 22 (starts 2027-05-06)

- **Theory:** How to propose a rollout to a manager: users, success metric, date, risk, and what you need from other teams.
- **Practice:** Draft the proposal outline and list the questions that other teams need to answer.
- **Project:** Write the rollout proposal for the Akselos AI product: named user group, success metric, date, an owner for each dependency, and what happens if the date slips.
- **Interview:** Mock interview 3 (60 minutes): full loop covering modeling, pipeline and system design.
- **Deliverable:** Rollout proposal sent to your manager.
- **Done when:** The proposal is sent, and you have a reply or a date for a decision.
- **Resources:** Your Akselos evaluation report.
- **Materials:** none yet.

#### Week 23 (starts 2027-05-13)

- **Theory:** Reread the self-test questions you rated lowest and the matching sections of your case studies.
- **Practice:** Targeted drills on the three lowest-rated topics, 30 minutes each.
- **Project:** Polish the three READMEs: problem, data, approach, results table, limits, how to run. Add one architecture diagram to Project 2.
- **Interview:** System design 4 (30 minutes): defect detection on a production line.
- **Deliverable:** Final portfolio: three repositories with READMEs.
- **Done when:** Someone unfamiliar with the work can run each project from its README in under 30 minutes.
- **Resources:** Self-test ratings.
- **Materials:** none yet.

#### Week 24 (starts 2027-05-20)

- **Theory:** Reread `DECISIONS.md` and the three case studies. Note which decisions you would change.
- **Practice:** Re-rate every skill in the skill gap table.
- **Project:** Write CV version 3 and a portfolio index page. Prepare tailored CV bullets for each company in the target list.
- **Interview:** Full mock interview, then tailor applications to the roles on the target list.
- **Deliverable:** **Checkpoint 3 decision:** stay, move, or extend the plan.
- **Done when:** You have written down the decision and the reason, based on offers, interview feedback and the Akselos rollout answer.
- **Resources:** Target company list; skill gap ratings.
- **Materials:** none yet.

---

## 6. Parallel track at Akselos

About 1 hour a week. Due dates follow the plan start date of 10 Dec 2026. Keep company data out of any public repository.

| # | Week | Due | Task | Why it matters |
|---|---|---|---|---|
| 1 | 1 | 2026-12-10 | Keep a decision log for the AI product: add an entry whenever you make a modeling or rollout decision, with the reason and the outcome. | Gives you real stories for interviews and evidence for the CV. |
| 2 | 4 | 2026-12-31 | Ask your manager for a named user group and a date for an internal rollout of the AI product. Bring a one-paragraph statement of the problem, the users and the metric. | A dated answer shows whether production experience is available at Akselos, which decides how hard to search outside. |
| 3 | 6 | 2027-01-14 | Re-evaluate the anomaly detection model with imbalance handling and a validation split by asset or by time. Report PR-AUC and precision at an alert budget. | Closes the gap the interview exposed, on real industrial data. |
| 4 | 7 | 2027-01-21 | Compare gain, permutation and SHAP importance on the anomaly model and review the results with a domain engineer. | Domain engineers trust a model they can question, and it gives you a real example for interviews. |
| 5 | 12 | 2027-02-25 | Add tests for data schema and leakage to the anomaly pipeline, and log runs in MLflow or the tracking tool the team already uses. | Turns the proof of concept into something another engineer can rerun. |
| 6 | 15 | 2027-03-18 | Add drift checks on sensor inputs and a simple alert when a feature leaves its training range. | Monitoring is the part of production ML that proofs of concept usually skip. |
| 7 | 20 | 2027-04-22 | Write a one-page evaluation report for the anomaly work and ask a colleague for feedback. | Practice explaining results to readers outside ML. |
| 8 | 22 | 2027-05-06 | Send the rollout proposal: users, metric, date, owners, and the fallback if the date slips. | Creates a decision point you can use at checkpoint 3. |

---

## 7. Interview self-test

Rate each answer without notes: 1 = cannot answer, 5 = can defend it under questioning. Pass mark: 4. Questions 1 to 13 are due at checkpoint 1 (week 8), 1 to 23 at checkpoint 2 (week 16), and all 29 at checkpoint 3 (week 24). Record your ratings in the sheet.

| # | Week | Topic | Question | A good answer covers |
|---|---|---|---|---|
| 1 | 1 | Imbalance | You have a dataset with 1% positives. What would you do? | Clarify the cost of each error type and how the scores will be used. Check label quality and leakage. Build a baseline. Choose PR-AUC and recall at an alert rate, not accuracy. Use time-ordered or grouped validation. Then try class weights, resampling and threshold choice, and set the threshold from the cost of errors or the alert capacity. Ask whether the 1% will hold in production. |
| 2 | 2 | Metrics | Why is accuracy a bad metric here, and when is ROC-AUC misleading? | A model that predicts all negatives scores 99% accuracy. ROC-AUC changes little when negatives dominate because the false positive rate stays small. PR-AUC and recall at an alert rate show the workload and the catch rate. Always report prevalence. |
| 3 | 3 | XGBoost | Why XGBoost instead of a neural network on tabular data? | Gradient boosting is a strong default on tabular data, handles mixed scales and missing values, needs less tuning and trains fast. Neural networks fit very large, multimodal or sequential data. Say how you would test the claim on your data. |
| 4 | 3 | XGBoost | What do learning rate, max_depth, min_child_weight, lambda and gamma do? | Learning rate scales each tree's contribution and trades off with the number of trees. Depth sets the order of interactions. min_child_weight and gamma stop splits on small or low-gain nodes. Lambda and alpha regularize leaf weights. Early stopping picks the number of trees. |
| 5 | 4 | Imbalance | Class weights, SMOTE or downsampling? What does scale_pos_weight change? | Weights reweight the loss and leave the data alone. Downsampling negatives is cheap on large data but shifts predicted probabilities. SMOTE-style oversampling is impractical on millions of sparse rows and can leak if done before the split. scale_pos_weight pushes predicted probabilities up, so calibrate before treating them as risk. Compare methods on the same time-ordered split. |
| 6 | 4 | Calibration | How do you check and fix probability calibration? | Reliability curve and Brier score. Platt scaling or isotonic regression fitted on data not used for training. Calibrate after the imbalance method is chosen, and recheck after retraining. |
| 7 | 5 | Features | How do you approach feature engineering on a new dataset? | Start from the decision and the entity being scored. Build aggregates, ratios, peer-normalized values and time windows. Check that each feature exists at prediction time. Record why each family exists and test it by ablation. |
| 8 | 5 | Missing values | How do you deal with missing values? | Find out why values are missing. Tree models can use missingness as a signal, so add flags. Fit any imputation on training data only. Do not impute fields that are related to the label. |
| 9 | 6 | Leakage | How do you detect data leakage? | Common sources: features computed after the outcome, target encoding without folds, preprocessing fitted on all data, duplicates across splits. Warning signs: one dominant feature, scores that are too good, a large drop under grouped or temporal splits. Checks: grouped split, shuffled-label test, feature availability audit. |
| 10 | 6 | Validation | How do you design train, validation and test splits for production-line parts like the Bosch data, and for drive-day data like Backblaze? | For the Bosch parts, split by time so the test parts were produced later, and evaluate on unsampled data. For Backblaze, group by drive so each drive is on one side, and split by time as well. Keep the test set untouched until the end. State what the split does not cover. |
| 11 | 7 | Importance | How do you determine feature importance, and what are its limits? | Gain and split counts favor high-cardinality and correlated features. Permutation importance on held-out data is more reliable. SHAP explains individual predictions. Correlated features share credit. Importance is not causation. |
| 12 | 8 | Noisy labels | How do you handle noisy or delayed labels? | Define the label window explicitly, audit a sample, separate label types, treat unlabeled as unknown rather than negative, account for the delay when evaluating, and track how labels arrive over time. |
| 13 | 8 | Tuning | How do you tune hyperparameters without overfitting the validation set? | Grouped or nested cross-validation, early stopping, a limited search space, intervals around the result, and one final test evaluation. |
| 14 | 9 | Spark | How would you build this pipeline in Spark, and where would it be slow? | Read Parquet, aggregate by key, compute window features, write partitioned Parquet. Shuffles occur at groupBy and joins, and skew appears on very large keys. Broadcast small tables and avoid collecting to the driver. |
| 15 | 10 | Spark | What is the difference between repartition and coalesce, and when does a join broadcast? | repartition does a full shuffle to a set number of partitions, coalesce reduces partitions without a full shuffle. A broadcast join sends a small table to every executor so the large table is not shuffled. |
| 16 | 11 | MLOps | How do you version models and data? | Log the code commit, a data version or hash, parameters, environment and metrics for each run. Use a registry with stages. Prove it by rerunning from a clean clone. |
| 17 | 12 | Testing | What tests would you write for an ML pipeline? | Schema and range checks, unit tests for feature functions, a leakage guard, a metric regression test, a smoke test on tiny data, and an API contract test. |
| 18 | 13 | Serving | Batch or online inference for this model, and why? | It depends on freshness and latency needs. Drive risk scores can be refreshed daily, so batch scoring with an API for single-drive lookups fits. Online serving needs features available at request time and a check for training-serving skew. |
| 19 | 14 | Deployment | How would you deploy this model? | Containerize, build and test in CI, load the registered model at startup, configure through environment variables, add health checks, roll out in stages, and keep a rollback path. |
| 20 | 14 | System design | Design a fleet failure prediction and replacement planning system. | Data sources, label definition and delay, features, model, alert budget, serving, monitoring, the operations feedback loop, and the cost of false alarms and misses. |
| 21 | 15 | Monitoring | How would you monitor this model in production? | Input drift, score drift, null rates, latency and errors, delayed performance when labels arrive, and alerts with named owners. |
| 22 | 15 | Drift | Model performance dropped after deployment. What do you do? | Check for pipeline breaks first, then data drift, then label or concept change. Compare against the training slice. Decide whether to retrain, roll back or recalibrate, and record what happened. |
| 23 | 16 | Retraining | When and how would you retrain, and how do you avoid promoting a worse model? | Retrain on a schedule and on triggers. Compare champion and challenger on the same recent holdout. Set promotion criteria in advance, and keep the previous model for rollback. |
| 24 | 17 | Time series | How does leakage happen in time-series and sensor data? | Random row splits put cycles of one unit on both sides, features can include future windows, and normalization over the whole series uses future information. Split by unit and by time. |
| 25 | 18 | Models | Why not start with an LSTM on sensor data? | Boosted trees on engineered windows are faster to build, easier to explain and often competitive. Move to sequence models when features cannot capture the pattern and the data volume supports it. |
| 26 | 19 | Anomaly detection | When would you use unsupervised anomaly detection instead of a classifier? | When there are few or no failure labels, failure modes are new, or labels arrive late. Use residual or isolation methods. Limits: choosing the threshold and the false alarm rate. |
| 27 | 19 | System design | Design predictive maintenance alerts for a fleet of machines. | Sensor data and labels, features, model, alert budget, delivery to technicians, the feedback loop, and monitoring. |
| 28 | 21 | System design | Design a sensor anomaly pipeline from sensor to alert. | Ingestion, storage, feature computation, detector, thresholds, alert routing, drift monitoring, and retraining. |
| 29 | 23 | System design | Design defect detection on a production line. | Camera and edge hardware, labeling, model, latency, cost of false rejects and misses, drift from lighting and product changes, and human review. |

---

## 8. Datasets

Check each download page and file format before starting. Agency sites reorganize often. Raw data folder on your computer: `F:\project\personal\healthcare\raw_data`.

| Role | Dataset | Size or years | Weeks | Link | Alternative | Notes and risks |
|---|---|---|---|---|---|---|
| Project 1 | Bosch Production Line Performance, numeric training file | About 1.18 million parts | 1 to 8 | [Kaggle](https://www.kaggle.com/c/bosch-production-line-performance/data) | | Start this download before week 1. Each training table is about 2.8 GB uncompressed and mostly empty cells, so it compresses well. A Kaggle login and acceptance of the competition rules are probably needed. About 0.58% of parts fail. Convert to Parquet with DuckDB, then delete the CSV. The competition used the Matthews correlation coefficient. |
| Project 1 | Bosch Production Line Performance, date training file | Same parts, timestamps per station | 3 to 8 | [Kaggle](https://www.kaggle.com/c/bosch-production-line-performance/data) | | Download during weeks 1 to 3. It is needed for time-ordered splits and the timing features in week 5. Skip the categorical file until everything else is finished. |
| Project 1 fallback | Scania APS Failure (UCI) | 60,000 training examples, 1,000 positive | 1 to 4, if needed | [UCI](https://archive.ics.uci.edu/dataset/421/aps%2Bfailure%2Bat%2Bscania%2Btrucks) | | Use only if the Bosch download is not finished by the end of week 2. It has 171 anonymized attributes. The challenge defines a cost of 10 for an unnecessary check and 500 for a missed faulty truck, which suits cost-based thresholds. |
| Project 2 | Backblaze Drive Stats, first quarter | One quarter of daily snapshots | 9 to 16 | [Backblaze](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data) | [Hugging Face](https://huggingface.co/datasets/backblaze/Drive_Stats) | One zip per quarter with one CSV per day. The column set can change between quarters, but `date`, `serial_number`, `model`, `capacity_bytes` and `failure` stay. In an older forum post the quarterly zips averaged roughly 0.6 GB and recent quarters are larger, so confirm the size on the page. Pick a quarter from 2021 or 2022 rather than the newest. Convert to Parquet once and delete the zip. A Parquet copy exists on Hugging Face; check whether its files are split by date before relying on it. Cite Backblaze if you publish results. |
| Project 2 | Backblaze Drive Stats, next consecutive quarter | The quarter after the first | 11 to 16 | [Backblaze](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data) | | Used for the out-of-time test and to see real drift. Download it in week 11 while you work on the pipeline. |
| Project 3 | NASA C-MAPSS turbofan engine degradation simulation | Four simulated sets | 17 to 19 | [PHM Society](https://data.phmsociety.org/nasa/) | [NASA data portal](https://data.nasa.gov/Aerospace/CMAPSS-Jet-Engine-Simulated-Data/ff5v-kuh6) | Run-to-failure data simulated under different operating conditions and fault modes. Say in the README that it is simulated. Check the file size before downloading. |
| Optional warm-up | Medicare Physician & Other Practitioners, by Provider and Service (2023, already downloaded) | 2023 | 9 | [CMS](https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners/medicare-physician-other-practitioners-by-provider-and-service) | [Data Rescue Project mirror](https://portal.datarescueproject.org/datasets/medicare-physician-other-practitioners---by-provider-and-service/) | Not used in any project. Keep it only as practice data for the week 9 Spark exercises while Backblaze downloads, then delete it if you need the disk space. |

---

## 9. Target companies

Start applying in week 12, 2 to 3 roles a week. Add roles, links, dates and next steps in the sheet's Applications tab.

| Company | Domain |
|---|---|
| Bosch / Bosch Global Software Technologies | Automotive, industrial technology |
| FORVIA HELLA | Automotive |
| Renesas | Semiconductor |
| Motorola Solutions | Computer vision, edge AI |
| BOS Semiconductors | Semiconductor |
| VinFast | Automotive |
| Symbotic | Robotics, warehouse automation |
| MiTek | Engineering technology |
| ABB | Automation, industrial technology |
| Hypmotion | Drones, autonomous flight |

Move only when the experience delta is clear: a role that gives you real data, production deployment and measurable impact, with remote work from HCMC and benefits that offset losing your current insurance. Do not resign without an offer.

---

## 10. Optional investigations

Added 10 Dec 2026 in this copy only; add it to the sheet too. These take no hours from the P0 weeks. Do one only when you have spare time, and cap each at the time-box below. They are not part of the 192 planned hours and not part of any checkpoint. (Exception since 20 Dec 2026: the NVIDIA foundation-model comparison below is now in Project 1, week 7.)

### Kumo Tabular (NVIDIA) on the Bosch problem

- **Source:** https://docs.nvidia.com/sdgm/structured-data-models/models/kumo-tabular
- **What the page says it is:** a pretrained in-context model for classification and regression on one table. It needs no training, tuning or feature engineering: you give it labeled context rows and unlabeled query rows plus a target column, and it returns class probabilities. It handles numeric and categorical features and missing values. Weights are public on Hugging Face (OpenMDW-1.1), and it can run through a library or a container. It was pretrained only on synthetic tables.
- **Question:** is it suitable for Bosch production line failure prediction, either as a competitor to XGBoost or as a cheap baseline?
- **Status (revised 20 Dec 2026):** moved into Project 1 as subtask 7.4 of week 7, no longer optional or after Checkpoint 1. The user asked for a method other than XGBoost, which "everyone has already applied" to Bosch. It is still a comparison against your own working model, not a new skill to master, and it needs the fixed rolling folds and the working feature set first. Since 22 Dec 2026 the working model has 767 columns, so 7.4 uses at most 100 chosen per fold; [foundation_model_plan.md](foundation_model_plan.md) replaces the method below.
- **Second candidate:** Kumo Relational ([page](https://docs.nvidia.com/sdgm/structured-data-models/models/kumo-relational), about 30M parameters): predicts a target from rows linked through keys without flattening them, and each row may only see records available at its prediction time. Its row, table and column limits and whether it needs a hosted service are on other pages; read them first. Optional, 1.5 hours.
- **Time-box:** 5 hours in all (0.5 survey and speed check, 1.5 setup, 2 scoring the folds, 1 write-up) to a go or no-go. Write the conclusion in `PROGRESS.md`. Stop at the survey if scoring one fold block is impractically slow on this machine.

**Questions to answer from the docs (the page's limits against this data):**

| Page says | Bosch has | Question |
|---|---|---|
| Context up to 60,000 rows | 1.18 million training parts, 6,879 failures | Which 60,000 rows? A 60,000-row random context holds only about 350 failures at 0.58%. Does a downsampled context (like the 5.5% sample) change the probabilities, and can they be corrected? |
| Up to 100 columns | 968 numeric, 2,140 categorical, 1,156 date features | Which 100 columns? Needs feature selection or engineered features (counts per station, timing), chosen on the training split only. |
| Pretrained only on synthetic tables | Real, sparse, anonymized data, mostly empty | Does it cope with 80% to 99% missing cells? |
| Accuracy may degrade when query and context rows come from different distributions | A time-ordered split by design | How much does it degrade on a later holdout? |
| Single table only | Separate numeric, categorical and date tables joined on `Id` | Fine once joined, but check the join size. |
| No mention of class imbalance | 0.58% failures | Are probabilities usable for PR-AUC, MCC and a chosen threshold? Calibration needs a check. |
| No GPU requirement stated | Poor network, local machine | Do the weights fit, and is a GPU needed? The page points to a GPU Sizing Guide and a blog post with benchmarks. Check the download size before starting (see Network rules). |

**Method (if you go ahead):**

1. Build the feature set (up to 100 columns; the working model's roughly 70 columns) from the training split only, and a context of up to 60,000 training parts.
2. Score the same rolling time-ordered folds used for XGBoost, on unsampled data.
3. Compare PR-AUC, MCC at a threshold chosen on validation, recall at a fixed alert rate and calibration, with bootstrap intervals.
4. Record cost: wall time, hardware, download size.

**Done when:** the PROGRESS.md note says go or no-go, with numbers against XGBoost on the same holdout, and the limits above are answered one by one.

**Honest limit:** one competition dataset with anonymized features tells you little about other problems. Report it that way, and do not put it on the CV unless it holds up on the time-ordered holdout.

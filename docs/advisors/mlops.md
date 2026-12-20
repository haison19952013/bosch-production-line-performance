# Advisor A: Bosch as an end-to-end ML product (MLOps track)

> Working draft written by an Opus advisor on 2026-12-20, kept as the evidence behind [../roadmap.md](../roadmap.md). The roadmap wins where they differ (it treats the Id-neighbour model as a labelled benchmark only, so the "model N in the contract" parts of this file are the optional full version). Tool sizes and the XGBoost wheel remark are unverified.

Advisor A's proposal, 2026-12-20. Nothing in the repo was edited. I read CLAUDE.md, docs/plan.md
(Project 1, weeks 6 to 16, week 21, self-test table), PROGRESS.md, `src/` (build, features,
splits, calibration, evaluation, my_dirs), the test layout (41 tests collected, all on synthetic
`tmp_path` fixtures, none read `data/`), `.gitignore` (already ignores `mlruns/`) and the model-side
proposal `plan_revision.md`. Target: engineering skills and a working product. Model quality is
advisor B's job; this pipeline must accept whatever model B delivers.

---

## 0. Facts that shape the proposal (and contradictions with the brief or plan)

1. **The plan says Project 1 is "not deployed. The deployment practice happens in Project 2"**
   (plan.md line 119), and Phase 2 (weeks 11 to 16) schedules MLflow, batch plus FastAPI serving,
   Docker, CI, drift monitoring, retraining and a cloud deploy for Backblaze. Doing all of that on
   Bosch now duplicates 5 of Project 2's 8 weeks. Section 2 resolves this by splitting the work and
   re-scoping Project 2; the user must update the sheet if they accept.
2. **No feature can be computed for one new part today.** Every feature file is written by a
   script that reads the whole Parquet table (`make_station_counts.py`, `make_path_features.py`),
   and `load_features()` joins those files by `Id`. That is fine for experiments but there is no
   code path for "score this part". This is the single biggest piece of engineering work and the
   main source of training-serving skew risk. It comes first.
3. **Fitted preprocessing lives in `docs/data/selected_columns.csv`** (kept columns, train mean and
   std). Rerunning `select_columns` silently changes the feature set for every consumer. A served
   model must carry its own frozen copy of that spec. (Minor: the file holds per-column summary
   statistics of the Kaggle data in a public repo. Aggregates are generally fine, but keep raw rows
   and model files out.)
4. **The label arrives almost immediately.** The prediction moment is the final quality check, and
   `Response` is the result of that check. So, unlike Backblaze (30-day delay), labels are delayed
   by minutes to hours, not weeks. The monitoring limit here is not delay, it is **rarity**: at 0.3%
   to 0.7% a window needs roughly 25 k to 40 k parts to contain 100 failures. This makes the Bosch
   monitoring story different from Backblaze's, which is good for avoiding duplication.
5. **1.18 M unlabelled Kaggle test parts are on disk** (`data/test_numeric.csv`, `test_date.csv`),
   interleaved in time with train (assumed, per `plan_revision.md`, not verified). They make a
   realistic "live traffic" stream with ~50% label coverage, and model B needs them anyway for
   neighbour features. No download.
6. **Agent limits**: in auto mode agents cannot edit `pyproject.toml`, run `docker`, or `pip
   install`. Adding dependencies (`uv add fastapi uvicorn httpx`), `[project.scripts]` entry points
   and pytest markers in `pyproject.toml` are edits the user makes or approves.
7. Brief says 41 tests: confirmed (`uv run pytest --collect-only`). No `.github/`, `models/` or
   `configs/` exist.

---

## 1. Target architecture

### 1.1 Picture

```
 raw CSV (train + Kaggle test, local only)
   |  src.build  (existing DAG, + convert test files)            data manifest (hashes, rows, schema) -> git
   v
 Parquet  --validate-->  part rows (numeric + dates, sparse)
   |
   |   ONE feature core:  build_features(parts, context, spec) -> X      <- used by all three paths below
   |
   +--> TRAIN   python -m src.train --config configs/model_s.toml
   |            -> bundle models/<name>/<version>/ {model.ubj, feature_spec.json, calibration.json,
   |                                               policy.json, metadata.json, reference_profile.json}
   |            -> tracking (MLflow local SQLite, full version)  -> registry.json (champion/challenger)
   |
   +--> BATCH   python -m src.score --bundle champion --parts <parquet> --out scores.parquet
   |
   +--> ONLINE  FastAPI (uvicorn, local)  POST /v1/score  GET /health  GET /v1/model
                     |
                     v
 scores + inputs log --> MONITOR  python -m src.monitor  (PSI/KS, station fill rates, score and alert
                                   rate, O/E calibration, windowed recall when labels arrive)
                     --> REPLAY   python -m src.replay   (time-ordered stream, delayed labels,
                                   retraining policies: never / scheduled / triggered, promotion rule)
                     --> docs/results/monitoring/*.md (markdown + figures, same pattern as today)

 CI (GitHub Actions, no real data): ruff, pytest (unit + leakage + parity), synthetic end-to-end
 smoke: synthetic Bosch-like data -> build -> train -> batch score -> API -> monitor.
```

### 1.2 Components, tool choices, lighter alternatives

| Component | Choice | Why | Lighter alternative | Heavier one (not now) |
|---|---|---|---|---|
| Orchestration | Keep `src.build` (own DAG); add steps for Kaggle test conversion and part tables | Already exists, tested, Windows-friendly | Same | DVC pipelines, Prefect, Airflow: duplicate `src.build`, nothing to gain on one laptop |
| Data versioning | `data_manifest.json` in git: per Parquet file sha256, row count, column-list hash; bundle metadata stores the manifest hash and a hash of the sorted training Ids | Data cannot be pushed; a manifest proves *which* data a model saw. Hashing ~1.3 GB of Parquet takes seconds | Row counts + mtime only | DVC with a local remote: copies 1 GB for no benefit when the remote cannot be shared. Learn DVC's idea for the interview; optional on Backblaze |
| Data validation | Hand-written `src/schema.py`: column names match `L\d+_S\d+_[FD]\d+` and the known set, Id unique int, values finite or null, `t_max >= t_min`, out-of-train-range values counted (warning, not error) | 4,264 generated columns make declarative schemas verbose; 40 lines cover it | Same | pandera (fine on Backblaze, where columns are few and named) |
| Config | TOML in `configs/`, read with stdlib `tomllib`; validated by a dataclass (pydantic once FastAPI is added) | No new dependency | Same | Hydra: too much for one model family |
| Training artefact | Bundle directory, XGBoost native `model.ubj` (not pickle) plus JSON side files | Portable, inspectable, version-safe; carries the frozen feature spec and the calibration and policy | Same | MLflow pyfunc model (Backblaze) |
| Tracking | MLflow Tracking, local `sqlite:///mlruns.db` (set explicitly; file store is being deprecated, I am not sure in which version it stops working) | Model B will run many fold, ablation and Optuna runs in weeks 6 to 8: tracking pays for itself now | Append-only `runs.jsonl` + generated markdown table (one hour of code) | MLflow server, W&B: need network or accounts |
| Registry | `models/registry.json`: `{champion: <version>, challenger: <version>, history: [...]}` plus `promote` and `rollback` commands with a written rule | Teaches what a registry *is* (pointer + audit log + promotion gate) in 2 hours; keeps MLflow Model Registry for Backblaze week 11 | Same | MLflow Model Registry with aliases (Backblaze) |
| Batch scoring | CLI over Parquet, chunked with pyarrow | Natural mode for replay, backfill and monitoring | Same | Spark (Backblaze) |
| Online scoring | FastAPI + pydantic + uvicorn, run locally | The user already knows FastAPI, so time goes to the contract, validation and parity, not the framework | Batch only | Docker + cloud (Backblaze weeks 14 and 16) |
| Explanations | XGBoost `predict(pred_contribs=True)` summed per station, top 3 stations in the response | Native, no `shap` call at serve time; station level matches the anonymized-feature rule | None | SHAP library per request |
| Packaging | `uv sync --frozen` from `uv.lock`; `[project.scripts]` entry points (user edits pyproject) | Reproducible env already exists | `uv run python -m ...` | **Docker: not on Bosch.** Docker Desktop on Windows needs WSL2 and a large install, and an image with the default Linux XGBoost wheel is large (I believe recent Linux wheels pull `nvidia-nccl-cu12`, hundreds of MB; `xgboost-cpu` avoids it, unverified for 3.4). Plan week 14 does Docker on Backblaze |
| CI | GitHub Actions on ubuntu: `astral-sh/setup-uv` with cache, `uv sync --frozen`, ruff, pytest, synthetic e2e smoke, a "no data files committed" check | Public repo, free minutes, no data needed | Local pre-commit only | Matrix builds, image builds (Backblaze) |
| Monitoring | Hand-written `src/monitor.py`: PSI (quantile bins from training), KS statistic (effect size, not p-value), null and fill rate per station, route-flag rate, unseen-path rate, score distribution, alert rate, O/E ratio, windowed recall at alert budget with bootstrap interval | About 120 lines, testable, and what interviews ask you to explain | Same | Evidently (dependency set is heavy, unsure of current list; the plan names it for week 15, Backblaze), Prometheus + Grafana |
| Model card, runbook | Markdown in `docs/` | Plan week 8 deliverable already | Same | Same |

### 1.3 Repo layout additions

```
configs/model_s.toml, model_n.toml        # written with model B; the hand-off format
src/schema.py        # column spec, batch validation
src/featurize.py     # build_features(parts, context, spec): the one feature core (or inside features.py)
src/bundle.py        # save/load bundle, metadata (commit, dirty flag, hashes, versions, seeds)
src/manifest.py      # data manifest
src/train.py         # python -m src.train --config ...
src/score.py         # python -m src.score ... (batch) + score_frame() used by the API
src/api.py           # FastAPI app (thin: validation + score_frame)
src/monitor.py       # drift and performance functions
src/replay.py        # python -m src.replay
src/registry.py      # champion/challenger pointers, promote, rollback
src/synthetic.py     # Bosch-like synthetic generator for tests and CI
tests/test_parity.py, test_leakage_asof.py, test_bundle.py, test_api.py, test_monitor.py, test_e2e_synthetic.py
.github/workflows/ci.yml
models/  (git-ignored)   mlruns.db (git-ignored)
docs/architecture.md, docs/model_card.md, docs/runbook.md, docs/results/monitoring/
```

---

## 2. Relation to Phase 2 (Backblaze): what to build where

Principle: **Bosch builds the "ML product core on one machine" and its template; Backblaze adds
scale, infrastructure and the real-world failure modes Bosch cannot show.** Bosch's distinctive
lessons are the serving contract with cross-part context, skew and as-of leakage guards, and
monitoring under extreme rarity with short label delay. Backblaze's distinctive lessons are Spark,
30-day delayed labels with censoring, schema changes between quarters, containers and cloud.

| Capability | Bosch now | Backblaze (Phase 2) | Reuse |
|---|---|---|---|
| Config-driven train command + bundle + metadata | **Build** | Reuse the pattern, swap in MLflow pyfunc | `bundle.py`, `manifest.py` copied/adapted |
| Experiment tracking | **MLflow tracking, local SQLite** (serves B's experiments) | Week 11 practice is then already done; spend it on the registry | MLflow setup |
| Model registry | `registry.json` + promote/rollback (concept) | **MLflow Model Registry with aliases** (week 11) | Promotion rule text |
| Batch scoring | **Build** | Spark daily job (week 13) | `score_frame` pattern |
| Online API | **Build** FastAPI, local, with parity test | Reuse the template; add SHAP reasons per drive (already planned) | `api.py` skeleton, parity test |
| Synthetic-data CI | **Build** (ruff, pytest, e2e smoke) | Reuse workflow; **add Docker image build** (week 14) | `ci.yml` |
| Docker | **No** | **Yes** (week 14) | n/a |
| Cloud deploy | **No** | **Yes** (week 16) | n/a |
| Drift monitoring | **Build** library + replay over Bosch timeline (prior shift, route mix, rarity) | Reuse `monitor.py`; add schema-change and null-rate-per-SMART-column monitoring, 30-day delayed performance (week 15) | `monitor.py` |
| Retraining | **Replay simulation** comparing never / scheduled / triggered | Champion/challenger on a genuinely new quarter + written rollback (week 16) | `registry.py`, policy code |
| Data validation | Hand-written schema checks | pandera or the same, plus column-set changes between quarters (week 12) | `schema.py` ideas |

**Recommended re-scope of Project 2** (user decision, update the sheet): week 11 drops "log three
runs to MLflow" (done on Bosch) and goes deeper on the registry and reproducibility from a fresh
clone; week 12 drops ruff/pre-commit setup (done) and focuses on Backblaze-specific schema and
censoring tests; week 13 reuses the API template, so the freed time goes to the Spark batch job and
SHAP reasons; week 15 reuses `monitor.py`, so the time goes to the real quarter-to-quarter drift
analysis. Net: roughly 6 to 8 Project-2 hours are freed, which repays the Bosch full version
(section 4). Project 2 stays non-redundant because Docker, cloud, Spark, MLflow registry and
30-day delayed labels all remain there.

If the user wants to keep Project 2 exactly as planned, do only the Bosch **MVP** (section 4),
skip MLflow on Bosch, and treat the rest as Backblaze work.

---

## 3. Prediction moment and serving contract

### 3.1 Prediction moment

**The part has passed its last station and is about to enter the final quality check.** Its own
numeric and date rows are complete; its last timestamp `t_max` exists. Decision: flag for extra
inspection (cost assumption 10 per false alarm, 500 per miss, as now). This is not an early warning
at an earlier station; say so in the model card. An early-warning variant (features truncated at
station k) would need a separate model and a `stage` field; out of scope.

Latency need: seconds, not milliseconds (a part waits at the check). So online is justified by
"the line controller asks per part", not by latency. Batch (or micro-batch per time window) is the
natural mode for backfill, replay and monitoring. Both share one `score_frame()`.

### 3.2 Request (v1)

```json
POST /v1/score
{
  "model": "champion",                       // or "S", "N", or an explicit version
  "parts": [
    {
      "id": 1234567,                         // serial; only a key for model S, a feature input for model N
      "numeric": {"L0_S0_F0": 0.03, "L3_S32_F3850": -0.12},   // sparse: absent key = not measured
      "dates":   {"L0_S0_D1": 82.24, "L3_S32_D3851": 85.01}   // sparse
    }
  ],
  "context": {                               // only needed by model N; optional
    "as_of": 85.40,                          // time of the request (>= every part's t_max)
    "window": [80.0, 85.40],                 // interval for which the caller asserts the list is complete
    "started_parts": [{"id": 1234568, "t_min": 82.24}, ...]
  }
}
```

- Sparse dicts, not 4,264-wide arrays: absence means "not measured", which is the signal the route
  counts are built from. Null and absent are treated the same.
- Validation (pydantic + `schema.py`): unknown column names -> listed in `warnings` and ignored
  (not 422, because a renamed column should not take the line down; 422 if more than N% unknown);
  non-finite values -> 422; `t_max` derived from `dates`; an empty part -> scored by S with a
  warning (582 such parts exist in train).
- Batch size limit (e.g. 1,000 parts) and a request id echoed back.

### 3.3 Response (v1)

```json
{
  "request_id": "...",
  "model": {"name": "bosch", "version": "2027-01-30T1015-ab12cd3", "variant": "N",
            "feature_spec_hash": "...", "trained_on": "train+valid, t < 1290.3"},
  "results": [
    {"id": 1234567, "variant_used": "N", "fallback_reason": null,
     "probability": 0.031,                   // calibrated (odds correction), comparable across versions
     "raw_score": 0.62,
     "flag": true, "rule": "cost_10_500 (p >= 0.0196)",
     "top_stations": [{"station": "L3_S32", "contribution": 1.7}, ...],
     "warnings": ["3 unknown columns ignored"]}
  ]
}
```

Logged per scored part (for monitoring): request id, part id, model version, variant used,
probability, flag, fill rate per station, path id or "unseen", timestamp. No raw values in the log
beyond what monitoring needs.

### 3.4 Models S and N in one contract

- The bundle's `feature_spec.json` declares `requires_context: false` (S) or `true` (N), and the
  context rule (`cutoff: neighbour.t_min <= part.t_max`).
- **Context is passed in, the service stays stateless** (v1). The service enforces the cut-off
  itself: context entries with `t_min > part.t_max` are dropped before featurization. This is the
  serving-side leakage guard and it is unit-tested.
- **Fallback**: if the champion is N and `context` is missing, or `window` does not cover
  `[part.t_max - W, as_of]` (W from the spec, the span the neighbour features look at), the part
  is scored by the paired S model, with `variant_used: "S"` and a `fallback_reason`. The registry
  therefore promotes **pairs** (N with its S fallback), and monitoring reports the fallback rate.
- **Batch path for N** needs completeness too: score a window only after a *watermark* (window
  end + a lag so that late start events are in). In replay this is exact; say in the docs that a
  real line would need an event feed of part starts.
- **Stateful option (full version, optional)**: `POST /v1/parts/started` events into a small
  DuckDB or SQLite table, so clients send only the part; the service queries the as-of context.
  This is "feature store lite" and a good interview story, but it adds state, so it comes last.
- What depends on model B: whether N exists at all (E1b legitimacy), the exact neighbour features
  and window W, and whether delayed-label features (E5) exist. Delayed-label features would need a
  third context element (`recent_results`: id, t_max, response, result_time) with the cut-off
  `result_time < part.t_min - delay`; the contract reserves that field but v1 does not implement it
  unless E5 passes.

---

## 4. Ordered build plan

Hours are project hours. Plan budget is ~8 h/week (4.5 project). Model B asks for ~22 h of
must-do work in the same period, so the two proposals compete for time (section 8).

### MVP (about 20 h): "one model, three paths, provably the same, tested in CI"

| # | Deliverable | Done when | Skill | h | Interview question it answers |
|---|---|---|---|---|---|
| M1 | **Feature core** `build_features(parts, context, spec)` for model S features (route counts per station, flag, kept raw columns) as a pure function of part rows; build scripts call it in batches | Parity test: for 2,000 random Ids (incl. failures and the flagged route), output equals the columns of `station_counts.parquet` and `load_features()` exactly (float32); existing experiment numbers unchanged | Training-serving skew, refactoring under tests | 3 | "How do you prevent training-serving skew?" |
| M2 | **Train command + bundle**: `src.train --config`, writes model.ubj, frozen feature spec (from training window only), calibration params, policy, metadata (git commit + dirty flag, config hash, data manifest hash, training-Id hash, seeds, Python/xgboost/numpy/pandas versions, uv.lock hash, train window, prevalence); `data_manifest.json` | Two runs of the same config give the same spec and manifest hashes and predictions equal within 1e-6 (fix `nthread` in the reproducibility test; PROGRESS notes multithreaded runs are not bit-exact); refuses a "release" build from a dirty tree without `--allow-dirty` | Reproducibility, artefact design, config-driven pipelines | 5 | "How do you version models and data?" "Could you reproduce last month's model?" |
| M3 | **Batch scorer** `src.score` (chunked, writes scores + flag + version) + ingestion validation (`schema.py`) | Scoring the valid split with the bundle reproduces the experiment script's PR-AUC exactly; a malformed batch (bad column, duplicate Id, `t_max < t_min`) is rejected with a clear message; scores all 1.18 M Kaggle test parts (after B's conversion) without loading a whole table | Batch inference, data contracts | 3 | "Batch or online, and why?" |
| M4 | **Synthetic generator + CI**: `src/synthetic.py` makes Bosch-shaped data (real naming scheme, sparse, a planted route signal, timestamps); `.github/workflows/ci.yml`: ruff check, ruff format --check, pytest, e2e smoke (synthetic -> train -> score -> monitor stub), "no `.parquet/.csv/.ubj` tracked" check; `@pytest.mark.data` for local-only tests | CI green on push in under 3 minutes; data-marked tests skipped in CI and pass locally | CI for ML, testing without data | 4 | "What does your CI run for an ML repo?" |
| M5 | **FastAPI service**: `/health` (bundle loaded, version), `/v1/model`, `/v1/score` per section 3, loads the champion at startup, pydantic validation, top-3 stations from `pred_contribs` | **Parity**: API and batch scores identical for 200 real parts (local) and for synthetic parts (CI, via `TestClient`); invalid input gives 422 with field names; p50/p95 latency for 1 and 100 parts recorded in the README | API design, contracts, parity | 4 | "How would you serve this model?" "How do you handle bad input?" |
| | short architecture note in `docs/architecture.md` (diagram + prediction moment + contract) | | | 1 | "Walk me through your system" |

**Total ~20 h.** MVP works with model S alone, so it does not wait for model B.

### Full version (MVP + about 21 h)

| # | Deliverable | Done when | Skill | h | Interview question |
|---|---|---|---|---|---|
| M6 | **Model N in the contract**: context input, server-side cut-off, S fallback, pair promotion | As-of invariance test (adding later-starting parts to context changes nothing); fallback test; N parity batch vs API on 200 parts | Point-in-time correctness | 3 | "How do you build features that use other entities without leaking?" |
| M7 | **Tracking + registry**: MLflow local SQLite in `src.train` and in B's fold runner (params, fold metrics, bundle as artefact); `registry.json` with `promote` (gate: challenger beats champion on the agreed fold rule, calibration O/E within band) and `rollback` | A promoted bundle is served after restart; rollback restores the previous version in one command; MLflow UI shows B's runs | Tracking, registry, release gates | 4 | "How do you decide to ship a new model?" "How do you roll back?" |
| M8 | **Monitoring library** + reference profile written at training time (quantile bins per feature, station fill rates, path frequencies, score distribution) | Detectors fire on injected drift (drop all `L3_S33` measurements in a window; shift a `L1_S24` column by 1 std) and stay quiet on a held-out slice of the training period (false-alarm rate stated) | Drift detection, thresholds | 4 | "How would you monitor this model?" |
| M9 | **Replay simulation** (section 6) with retraining policies and a monitoring report per window | `docs/results/monitoring/replay.md` shows per-window drift, alert rate, O/E, recall with intervals, and cumulative cost per policy; reruns identical | Retraining strategy, delayed labels, simulation | 6 | "Performance dropped after deployment. What do you do?" "When do you retrain?" |
| M10 | **Model card + runbook**: what is served, assumptions, prevalence by period, operating rule, known failure modes, how to restart, promote, roll back | Someone else can follow the runbook from a fresh clone (with data) | Communication | 3 | "What are the limits of your model?" |
| M11 | Optional: stateful part-start store (`/v1/parts/started`), pre-commit hooks | Context from the store equals context from Parquet for a replayed hour | State, feature store concept | 3 | "What is a feature store for?" |

**Full ~41 h.** Order: M1 to M5 now (slack before 2027-01-14 and alongside B's E1 to E3), M6 and
M7 when B delivers a model N and starts fold runs, M8 to M10 after B's final evaluation is locked
(late plan week 8) or in the freed Project 2 hours (section 2). If time runs short, drop M11, then
shrink M9 to two policies (never, scheduled).

---

## 5. Quality gates

| Gate | Test | Runs in CI? |
|---|---|---|
| Feature parity (skew) | `build_features` on N Ids == build-step Parquet columns (local, real data); on synthetic: batch path == per-part path | Synthetic yes; real `@data` local |
| Score parity | Experiment script score == `src.score` == API, tolerance 1e-6 | Synthetic yes; real local |
| As-of leakage | Property-style loop (random synthetic timelines): adding parts with `t_min > part.t_max` to the context, or editing them, leaves the part's features and score unchanged | Yes |
| Server-side cut-off | API drops future context entries and says so | Yes |
| Delayed-label leakage (only if E5) | Flipping labels whose `result_time >= cutoff` changes nothing | Yes |
| Train-only fitting | Spec (kept columns, train stats, path buckets) recomputed from training Ids alone equals the bundle's spec; bundle metadata training window ends before evaluation start | Synthetic yes |
| Test-split lock (B's protocol) | Any fit/selection function raises if a test-split Id is present unless `docs/results/final_test.md` exists; replay refuses test-period labels before that | Yes (synthetic split) |
| Reproducibility | Same config twice -> same hashes, predictions within 1e-6 (`nthread` fixed); metadata fields present and non-empty | Synthetic yes |
| Metric regression | Fixed-seed synthetic pipeline: PR-AUC and recall@1% equal stored values within tolerance | Yes |
| Input validation | Bad columns, NaN/inf, duplicate Id, `t_max < t_min` rejected | Yes |
| Calibration sanity | Mean corrected probability within a band of the training prevalence on training-period holdout | Local |
| Public repo hygiene | Fail if any `*.parquet`, `*.csv` under `data/`, `*.ubj`, `mlruns.db` is tracked | Yes |
| Lint and speed | ruff check + format; unit tests under 1 minute (CLAUDE.md), e2e smoke under 2 minutes | Yes |

CI never has real data. The synthetic generator is the key enabler: it uses the real naming
scheme (`L{l}_S{s}_F{n}`, `_D`), sparsity, a planted "visit S32 and skip S33" route and timestamps,
so every code path runs. Model files from real data are never committed (they are derived from
Kaggle data; I am unsure of the licence position, so stay conservative).

---

## 6. Monitoring and retraining: what this dataset honestly allows

**What can be monitored**
- *Input drift*: per-station fill rate (the route mix, which is where the signal is), route-flag
  rate, unseen-path rate (already known to rise from 6% to 10% between valid and test), PSI per
  kept column on non-null values aggregated to station level. Use effect-size thresholds (PSI >
  0.2, KS statistic > 0.1); p-values are meaningless at 50 k rows per window.
- *Prediction drift*: score distribution PSI and the alert rate under the probability rule (this is
  what an inspection team must staff, so it is the most operational number).
- *Calibration drift*: O/E ratio = observed failures / sum of predicted probabilities per window.
  The failure rate moves between 0.23% and 1.04% across 20 time bins, so prior shift is the main
  expected drift; O/E catches it directly.
- *Performance*: recall at the alert budget and precision of flags per window, with a part
  bootstrap interval, once labels arrive. Windows sized by **failure count** (>= 100 failures),
  not by time; per-window PR-AUC is too noisy to alert on.

**What cannot be claimed**: causes (anonymized features), real label delays (assumed short; a
parameter), real operating volumes (Kaggle Ids are a sample), and whether a real line would have
an event feed of part starts (needed for model N).

**Replay simulation (M9)**
1. Stream = all parts (train split labelled + Kaggle test unlabelled) ordered by `t_min`, cut into
   windows of ~100 labelled failures. Initially the replay covers **train and valid periods only**;
   test-period labels are read only after B's `final_test.md` lock exists, and then once.
2. Initial champion trained on the first ~40% of time (same origin as B's first rolling fold, so
   numbers are comparable with B's fold table).
3. Per window: score (batch path), log, compute drift against the reference profile; labels of the
   window arrive at window end + delay (parameter); performance computed on the labelled half.
4. Policies: P0 never retrain; P1 retrain every k windows on all data so far; P2 retrain when a
   trigger fires (O/E outside [0.5, 2] for 2 windows, or station-fill PSI > 0.2, or recall below
   the lower band of the training estimate); challenger trained on data so far, promoted only if
   it passes the registry gate on the latest labelled window(s), decided before the next window
   is seen (shadow mode).
5. Output: per-window table and figures, cumulative cost and alerts per policy, number of retrains,
   false-alarm count of the triggers on stable windows.
6. Demonstrability: also run one injected-drift scenario (a station disappears mid-stream) to show
   the detectors and the fallback behaviour.

Honest expectation: triggers will fire mostly on prior shift; retraining gains will probably be
within the noise of ~100-failure windows. That is a fine result and a strong interview answer
("we retrained on a schedule because the trigger mostly saw base-rate swings, and recalibrating
the odds was cheaper than retraining"). The replay *is* B's rolling-origin evaluation run as a
stream, so the code can share B's fold function.

---

## 7. What stays the user's own, and what is not worth doing

**User's own**
- Theory and Practice items, all interview answers, the recorded mock interviews, self-test ratings,
  the manager item (named user group and date), the Backblaze download, the Google Sheet.
- `exercises/*/work/`: hints and review only.
- Decisions: accept the Project 2 re-scope; whether model N is presented; the cost assumption;
  whether to spend slack hours on MVP or on B's experiments first.
- **Recommended hands-on (skill value)**: the user should personally write at least M5 (API +
  contract), the PSI/KS functions in M8, and the retraining-policy logic in M9, and pair on M1. If an
  agent writes everything, the interview answers will be thin. Agents fit best for the synthetic
  generator, CI YAML and boilerplate. This is a suggestion; the user decides.
- Interview drills that come out of this: "walk me through your system" (architecture note), "how
  do you prevent skew", "how do you version models and data", "when do you retrain".

**Risky or not worth it**
- Docker and cloud on Bosch (duplicates weeks 14 and 16, large downloads on a poor network).
- DVC with a local remote, Airflow/Prefect, Kubernetes, Feast, Evidently, Grafana: overhead without
  a new lesson at this scale.
- Committing real-data model files or score files to the public repo.
- Building the online API before the feature core and parity test (skew bugs hide in the API).
- Implementing delayed-label features in the contract before B shows they help (E5).
- Treating replay performance as a fresh test estimate; it reuses periods B selected on.

---

## 8. Dependencies and conflicts with the model side (B)

| # | Item | Nature | Proposed resolution |
|---|---|---|---|
| 1 | **Feature code shape** | B's neighbour features will naturally be DuckDB window queries over the whole table; serving needs a per-part as-of version | B writes features as `f(parts, context, cutoff)`; the window query is the batch implementation; parity test between them is part of B's "done" |
| 2 | **Hand-off format** | A needs a stable interface | B delivers a config (features, params, pass share, weight, trees), the calibration parameters (pass share, `scale_pos_weight`) and the operating rule; `src.train` consumes it. Experiments may stay as scripts, but the final model must come out of `src.train` |
| 3 | **Test discipline** | Replay and monitoring could read test labels | Share B's lock: fit/selection guard and replay both refuse test labels until `final_test.md` exists |
| 4 | **Time budget** | B must-do ~22 h + A MVP ~20 h exceeds weeks 6 to 8 project time (13.5 h) plus realistic slack | Suggested order: B's E1, E1b, E2 and A's M1 to M3 in the slack (M1 also simplifies B's E1 code); A's M4, M5 in plan week 6 alongside E4; A's M6, M7 in week 7; B's E8/E10 in week 8; A's M8 to M10 in freed Project 2 hours. The user should choose which side gets priority if slack is short |
| 5 | **Kaggle test conversion** | Both need `test_numeric` and `test_date` as Parquet | One `src.build` step, shared; B's E1 already plans `test_date` |
| 6 | **Model N legitimacy (E1b)** | If the Id signal is outcome-driven, N is a demo only | Contract still supports context (it is a reusable skill), but the champion is S and N is never promoted |
| 7 | **Final training on train + valid** (B's E8) | Reference profile and metadata window must match | Bundle records the training window; the reference profile is built from that window |
| 8 | **Fold function** | Replay and B's rolling folds should not diverge | One `rolling_folds()` in `src/splits.py` used by both |
| 9 | **Calibration** | API returns calibrated probability; depends on B keeping the odds formula or replacing it | Calibration is a bundle file with a `method` field; API code does not assume the formula |
| 10 | **Threshold rule** | B prefers p >= 1.96% (no fitted threshold) and a top-k% budget | Policy file supports both; online can only apply the probability rule per part, a top-k% budget is a batch/window concept. B should know the online path cannot apply a rank-based budget without a running quantile estimate |

---

## 9. Uncertainties

- MLflow and FastAPI download sizes on this network are not measured; check on a branch before
  committing to M7 (`uv add` then inspect `uv.lock` diff). MLflow's default backend behaviour in
  current versions is from memory.
- XGBoost Linux wheel dependency on `nvidia-nccl-cu12`, and `xgboost-cpu` availability for 3.4, are
  from memory; it matters for CI install time only (GitHub's network, cached).
- Kaggle test parts interleaving in time is assumed (B checks it in E1).
- Hours are estimates for an engineer who knows FastAPI and pytest; M1 could take longer if the
  per-station counting has to change to stay fast in batches (the 900-term DuckDB crash).
- Short label delay is an assumption about the process (final check result), not stated by Bosch.

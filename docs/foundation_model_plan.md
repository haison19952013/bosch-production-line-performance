# Plan 7.4: NVIDIA Kumo Tabular against the XGBoost model

**Status (2026-12-26): done, NO-GO.** Results: [main comparison](results/foundation_model.md), [more columns, time and memory](results/foundation_model_columns.md), [stations](results/foundation_model_stations.md). Section 7 has the measured answers; the other sections are the plan as written before the run.

**How it started.** The tables are prepared (step P). Versions rechecked: SDM 0.4.0 is still the newest, the limits are unchanged, torch 2.14.1 for CUDA 13.0 exists for Windows. Stage A passed on Windows: finite scores, the same score alone and in a batch (difference 1e-7), PR-AUC 0.198 at 10% failures, and only the classifier file was downloaded.

**Changes made before any score of the model was seen (2026-12-26):**
- **Scaling of numbers.** NVIDIA's preparation has three ways to scale numbers and rotates them over the members of one ensemble. With one draw at a time every draw would get the first way. The scoring script rotates them over the draws, which is what an ensemble of eight would do.
- **Passes come from the fold's 30% pool**, the same one the XGBoost model draws from, not from all training passes. The pass shares in section 4 are calculated accordingly.
- **Settings of the XGBoost model** are those of 24 Dec 2026, also for ranking the columns and for XGBoost with 100 columns.
- **Files.** The helper functions are in `src/research/context.py`, not in `src/context.py`. Steps P and scoring are `scripts/experiments/kumo_prepare.py` and `kumo_score.py`.

Written 2026-12-22. Plan only: nothing was installed or downloaded except web pages and one paper PDF. "Estimate" marks my own arithmetic, not a measurement or a published figure.

**Approved by the user on 2026-12-26:** the downloads, the separate environment, the licence of the weights and the decision rule in section 4. The rule is also in the docstring of `scripts/experiments/kumo_report.py`, committed before the first scoring run.

**Two extras, fixed on 2026-12-26 before any score of an evaluation part was seen. They never change the go or no-go:**

1. **More columns.** The small model with up to 500 columns per fold (same ranking, only columns with a positive gain; 500 is the most that NVIDIA's preparation gives to one estimator), 60,000 parts per context, 8 draws. If that does not fit in 12 GB, 45,000 or else 30,000 parts; memory alone decides. The small model with the main run's 100 columns is run as well, so that columns and model size are not mixed up. Question: do more columns help this model?
2. **Which stations does it use?** The large model with 100 columns and draw 0. All columns of a station are shuffled together between the evaluation parts of a block, as in week 7.3, and the fall in PR-AUC is measured. To save time: every failure and 14,000 random passes per block, with the passes weighted up to their real number, and one shuffle per station. XGBoost with 100 columns is measured on the same parts with the same shuffles. Question: do two very different models rely on the same stations? It describes the models, not causes.

## 1. Recommendation and biggest risk

**Recommendation: go, natively on Windows, in an isolated script environment, scoring all 567,917 parts.** The published numbers suggest that the largest model fits in 12 GB at 60,000 rows by 100 columns, and that full scoring takes about 1 to 1.5 hours of GPU time (estimate). No subsampled evaluation is planned. Start with a CPU check that costs about 0.3 GB, before the 1.9 GB CUDA build of PyTorch.

**Biggest risk to running it:** Windows is not officially supported or tested. The project's CI workflow uses `ubuntu-latest` only [S1]. The one piece of positive evidence is a third-party repo that ran the small model on Windows 10 with Python 3.12, SDM 0.2.1 and torch 2.14.1+cu126 [S2]. Stage A tests exactly this.

**Biggest risk to a win:** our problem sits where the authors say the model is weaker. Pretraining tables are i.i.d. and do not cover temporal dependence. On temporal splits the large model is third, close to the leader; above 100,000 training rows it is ninth, behind tuned tree ensembles among others [S3, section 9]. It also sees 100 columns, against 767 for the XGBoost model. A no-go is a likely and useful result.

## 2. What the sources say

### 2.1 Limits

| Topic | Finding | Source |
|---|---|---|
| Context rows | Pretrained on up to 60,000. This is a training range, not a hard cap: accuracy may degrade far beyond it. The *Client* library caps context at 10,000 rows, so use the SDM library | [S4], [S5] |
| Columns | Pretrained on up to 100. The default recipe accepts up to 500 per estimator | [S4], [S6] |
| Classes | 10 per pass, more through error-correcting codes. We need 2 | [S6] |
| Missing values | Native: a dedicated missing-cell input, no filling needed. The prior includes near-empty column families (50% to 80% of columns filled for only 1% to 10% of rows), but in only about 5% of synthetic tables. Our data is plausible for the model, not typical | [S7], [S3, A.5] |
| Column types | Numerical and categorical. The default recipe turns categories into numbers. Codes must be declared categorical | [S7] |
| Numeric dtypes | No list of accepted dtypes found. Plan: float32 numerics, strings for categories | not verified |
| Distribution shift | Accuracy may drop when query and context distributions differ | [S4] |
| Imbalance | Rare positives can be under-represented in a natural-mix context. NVIDIA suggests trying positive shares of 10%, 25% and 50% on validation data | [S7] |
| Pretraining data | Synthetic tables only | [S4] |

**Licence.** Weights: OpenMDW-1.1. Free use, no restriction on outputs; redistribution must include the licence and origin notices; rights end if you sue over the model materials (patent or copyright) [S8]. Library: Apache-2.0 [S9]. For a public portfolio repo: publish code, scores and numbers freely, link to the weights, do not commit them. The Bosch data rules are separate and unchanged.

**Login.** The repositories are public and no Hugging Face token is needed [S10].

### 2.2 Route on this machine

- Package `structured-data-models` 0.4.0 (16 Dec 2026, "Alpha"), a pure-Python 0.55 MB wheel, Python 3.11 or later. Requires torch 2.7 or later, numpy, pyarrow, huggingface_hub, safetensors, jinja2 and typing_extensions [S11].
- Linux-only packages in its project file are test extras (`cudf`, `pyg-lib`), not core dependencies [S12]. cuDF is recommended for CUDA, not required [S9].
- On Windows, plain PyPI torch appears to be CPU-only (132 MB), so the CUDA build needs the PyTorch index.
- **No WSL2 or container is needed if stage A passes.** Correction to the brief: WSL2 with Ubuntu-22.04 is installed, and a Docker Desktop binary is present. Both were stopped or untested; they are a second route, not the first.
- The installed NVIDIA driver is 610.88 (Windows version string 32.0.16.1088). From memory CUDA 13.0 needs 580 or later, so `cu130` should work; the page I tried for this returned 404.

**Conflict with the project:** none visible. SDM puts no upper limit on numpy or pyarrow. I did not run the resolver. I still advise against `uv add`: it would put 2 GB of torch and an alpha package into the project lock for a one-off test. Instead the scoring script carries its own dependencies as inline metadata. uv then ignores the project's dependencies [S13], and `uv lock --script` pins them. `pyproject.toml` and `uv.lock` stay untouched.

### 2.3 Download sizes

| Item | Size | Stage | Source |
|---|---|---|---|
| SDM 0.4.0 wheel | 0.55 MB | A | [S11] |
| torch, CPU build for Windows | 132 MB (2.16.0; the 2.14.1 size was not checked) | A | search result for PyPI |
| pyarrow, numpy and small packages | tens of MB, partly in the uv cache already | A | estimate |
| Kumo small, classifier | 110 MB | A | [S14] |
| torch 2.14.1+cu130, Windows, cp312 | **1.9 GB** (cu126: 2.4 GB) | B | Aliyun mirror listing [S15] |
| Kumo large, classifier | **855 MB** | B | [S14] |
| Kumo medium, classifier (only if needed) | 246 MB | B | [S14] |

**Totals: about 0.3 GB for stage A, about 2.8 GB more for stage B, about 3.1 GB in all.** Regressor files (114, 250 and 863 MB) are not needed; the whole weights repo is 2.44 GB. That `task="classification"` fetches only the classifier file is my reading of the API; stage A confirms it by listing the cache. NVIDIA advises budgeting 25 GB of disk, which it calls conservative [S14]; C: has 215 GB free and F: has 383 GB.

### 2.4 Memory and speed

Published, all for the large model with numeric regression tables on an A10G (24 GB) [S16]:

| Setting | Fit | Predict | Peak memory in fit |
|---|---|---|---|
| 10,000 rows, 100 columns, 8 estimators, 100-row request | 9.5 s | 286 ms | 2.4 GiB |
| same, 50,000 rows | 67 s | 494 ms | not stated |
| same, 500 columns | 36.7 s | 593 ms | 5.0 GiB |
| same, 1 estimator | 1.9 s | 40 ms | not stated |
| 1,000-row request | not stated | 795 ms (T4: 8.1 s) | not stated |

The paper adds that a 24 GB GPU holds the large model with 100 features up to 100,000 rows, that classification and regression differ by at most 10% in time, and that 1,000 test rows take under 4 s at every measured shape on an H100 [S3, section 8]. No source gives numbers for an RTX 3060 or any 12 GB card.

**Estimates for the RTX 3060:**

- *Memory:* 2.4 GiB at 1M cells and 5.0 GiB at 5M cells give about 0.65 GiB per million cells plus 1.75 GiB. 60,000 by 100 is 6M cells, so about 6 GiB. It should fit, with room for a desktop. The caches of several estimators would add to this, so run one context draw at a time and clear it.
- *Time:* assuming the 3060 is about 3 times slower than an A10G, one draw costs about 30 s to fit plus 0.5 s per 1,000 rows. Eight draws over four folds: about 15 min fitting plus 40 min predicting, **about 1 hour**. Cross-check from the T4 figure: 568 requests at 8.1 s is 77 min for prediction.
- *Small and medium* are faster and lighter, with lower benchmark accuracy.

### 2.5 Imbalance and probability correction

The NVIDIA pages I read give no formula for a context enriched with failures. One troubleshooting page says Platt scaling is applied automatically, but it appears to describe another product; do not rely on it.

Use the project's own correction. With all training failures and a share `s` of the training passes in the context, the odds are inflated by `1/s`:

    p = odds_correction(p_raw, pass_share=s, scale_pos_weight=1.0)

`scale_pos_weight` is 1 because the context is not weighted. This is exact only if the model fully absorbs the class mix of its context, which an in-context model may not do. Therefore check mean prediction against the failure rate, per block. An error in this offset does not change PR-AUC inside a block, but it does change **pooled** PR-AUC and cost, because folds are mixed.

## 3. A point about column selection found on the way

The 702 raw columns of the XGBoost model were kept by a fill-rate rule fitted on the *train split*, which is the first 75% of train plus valid. That window contains all of evaluation blocks 1 and 2 and 33% of block 3 (computed from `split.parquet`). The rule uses no labels, so I expect the effect to be small, but it is not strictly "inside each fold". Plan 7.4 therefore starts from all 968 numeric columns and applies the same rule inside each fold. The XGBoost model itself stays as it is; add one sentence about this to the report.

## 4. Design, fixed before the run

**Columns, per fold (at most 100).**
1. Take the fold's training pool (all failures plus 30% of passes).
2. Pool: route flag, 51 counts, categorical columns with levels fitted on the fold, and every numeric column that is at least 1% filled among the sampled passes and not constant.
3. Fit XGBoost as in `src.model.working_model.fit` (seeds 0, 1, 2); rank by mean `total_gain`; keep the top 100 with positive gain.

Do not use the permutation or SHAP rankings from 7.3: they were computed on the evaluation blocks. Ranking by XGBoost gain favours XGBoost; say so in the report.

**Context, per fold.** All training failures plus random passes, 60,000 rows in total. Eight draws with seeds 0 to 7, each with its own passes; NVIDIA recommends a separate draw per estimator [S7]. Failure shares follow from the data:

| Fold | Training parts | Failures | Passes in a draw | Pass share `s` | Failure share of context | Evaluation parts / failures |
|---|---|---|---|---|---|---|
| 1 | 372,245 | 2,377 | 57,623 | 15.6% | 4.0% | 141,975 / 1,286 |
| 2 | 498,044 | 3,472 | 56,528 | 11.4% | 5.8% | 141,997 / 1,268 |
| 3 | 652,420 | 4,903 | 55,097 | 8.5% | 8.2% | 141,965 / 444 |
| 4 | 794,120 | 5,392 | 54,608 | 6.9% | 9.0% | 141,980 / 502 |

**Model.** Large, classification, `attention_backend="torch"`, float16 autocast, one estimator per draw, raw probabilities averaged over the eight draws, then corrected once (as the XGBoost model does over seeds). Weights revision v1.0.1.

**One configuration only.** Size, failure share and number of draws are not tuned on the evaluation blocks. The time-based fallback in stage B is the only allowed change, and it never looks at a score.

**Models in the report, all on the same 567,917 parts:**

| Name | Columns | Purpose |
|---|---|---|
| XGBoost model | 767 | The model to beat; saved scores, not refitted |
| XGBoost with 100 columns | the fold's 100 | the XGBoost model to XGBoost with 100 columns is the column effect |
| Kumo with 100 columns | the same 100 | XGBoost with 100 columns to Kumo with 100 columns is the model effect |
| XGBoost with 100 columns on draw 0 | the same 100 | Diagnostic: same rows as one Kumo context |

Kumo sees more distinct passes than the XGBoost model over its eight draws. In 7.1, giving XGBoost all passes with the full failure weight did not help (0.0776 against 0.0789). Without a weight it did (8.1: 0.1097 with all passes, 0.1039 with 10%), so keep this in mind when reading a gain.

**Measures.** `fold_report.summary` gives PR-AUC per block and pooled, recall at 1% and 3% alerts, cost with the alert rule of the XGBoost model (`follow_recent_rate`, then 10/510) and mean prediction. Add per block: failure rate against mean prediction, failure rate of flagged parts against their mean prediction, and `reliability_table`. Paired bootstrap with `boot_ap` (200 shared resamples of parts), as in earlier decisions. Also report the 20-time-block interval that roadmap rule 6 asks for; no code for it exists yet.

**Decision rule (goes into the script docstring before the first scoring run):**

> GO if, for Kumo with 100 columns minus the XGBoost model: (1) the 95% paired-bootstrap interval of pooled PR-AUC is above 0, (2) PR-AUC is not worse in at least 3 of 4 blocks, and (3) pooled recall at 3% alerts does not fall. Otherwise NO-GO. The part bootstrap decides, as in 7.1; if the time-block interval disagrees, the report says the result is not robust.

GO makes Kumo a candidate for the week 8 choice. It does not replace the XGBoost model by itself: cost at the alert rule of the XGBoost model, calibration and scoring time are reported next to it. Numbers to beat (the XGBoost model since 24 Dec 2026): PR-AUC 0.1116 pooled (blocks 0.1457, 0.1237, 0.0964, 0.0827), recall 0.215 and 0.241, cost 80.8%.

How to read the other comparisons (they never change the decision):

| Kumo with 100 columns against XGBoost with 100 columns | Kumo with 100 columns against the XGBoost model | Reading |
|---|---|---|
| better | better | GO |
| better | not better | Better model per column, but 100 columns cost too much |
| not better | not better | No advantage on this problem |

**What can be detected.** The raw-column test had an interval of about +/-0.006 between two XGBoost models. Two different model families will probably differ more, so expect to need a gain of about 0.01 (estimate). "No-go" then means "no gain we can show", not "equal".

## 5. Steps

"Wait" is machine time. Writing the code and report is a few minutes of agent time in total; checking and fixing is on top and hard to predict. Downloads depend on the line: 1.9 GB takes 32 min at 1 MB/s and 6 min at 5 MB/s.

| # | Step | Wait | Go on only if |
|---|---|---|---|
| 0 | Other experiment finished, GPU free, 7.3 branch merged; new branch `feat/foundation-model`. Recheck the PyPI version and the limits page | minutes | you approve the downloads |
| A | **CPU check, about 0.3 GB.** Small model, CPU torch. 1,000 context rows (100 failures) and 1,000 query rows (100 failures), both from fold 1's *training* parts, query from the later inner slice (`inner_time_split`). Never an evaluation block | download plus a few minutes | see 5.1 |
| P | Prepare: columns, contexts and query tables to `data/parquet/kumo/`; XGBoost with 100 columns scores. CPU only | about 5 to 10 min (estimate) | checks pass |
| B | **GPU check, about 2.8 GB.** Large model, one full fold 1 context of 60,000 rows, 4,096 query rows from the inner slice (context drawn only from the earlier part). Record peak memory, fit time and time per 1,000 rows; project the total | download plus about 5 min | see 5.2 |
| C | Commit the rule and settings if you want a dated record. Then score four folds by eight draws, saving after each draw so it can resume | about 1 to 1.5 h (estimate) | |
| D | Report, limits table, PROGRESS.md entry, tests, ruff | about 5 min | |

### 5.1 Stage A passes if

- `import sdm` works on Windows and the model loads.
- Every probability is finite, with missing cells and categories present.
- The same row gets the same score alone and in a batch, within 1e-4. This protects the rule that later parts must not change a score.
- PR-AUC on the query rows is clearly above their 10% failure rate. This is a sanity check only; 100 failures cannot rank models.
- Only the classifier file was downloaded.

### 5.2 Stage B: timing ladder, based on time and memory only

1. Projected total at most 2 h and peak memory below 11 GB: run as designed.
2. Otherwise 4 draws instead of 8.
3. Otherwise the medium model with 8 draws, then with 4.
4. Otherwise the small model with 8 draws (already downloaded in stage A).
5. Still over 2 h: stop, no-go for this hardware.

If memory is the problem, first reduce query rows per call. `offload="cpu"` is documented as needing `cuda-bindings`, which PyTorch's CUDA wheels install only on Linux [S17], so do not count on it here.

**Subsampling passes is the last resort.** If ever used: keep all failures and a random 25% of passes per block, weight each pass by 4 in every measure, and score the XGBoost model on the same parts. I tested this on the saved scores of the week 7 XGBoost model (30 draws):

| Passes kept | Rows to score | Weighted PR-AUC, mean | Standard deviation from sampling |
|---|---|---|---|
| all | 567,917 | 0.0880 | 0 |
| 50% | 285,725 | 0.0882 | 0.0018 |
| 25% | 144,401 | 0.0880 | 0.0034 |
| 10% | 60,319 | 0.0895 | 0.0055 |
| 5% | 31,577 | 0.0916 | 0.0089 |

Below 25% the noise is as large as the effects we look for. The paired difference should be less noisy, but I did not test that. `recall_at_rate`, `cost_at` and `boot_ap` take no weights today, so this route also needs new tested code. Fewer draws or a smaller model is the better saving.

### 5.3 Stop conditions

- Stage A fails and is not fixed within 45 minutes: go to the fallback.
- Stage B ends at step 5 of the ladder.
- Any test-split part reaches a table: `assert_no_test` raises; stop and fix.
- Non-finite probabilities in a real run.
- Five hours in total, or 2.5 hours of GPU time. Report what exists; a partial set of folds cannot give a GO.
- No second configuration after seeing fold scores. If an idea comes up, write it down as future work.

## 6. Files to create

| File | Runs in | Content |
|---|---|---|
| `src/context.py` | project | `draw_context(y, size, seed)` returning row positions and pass share; `rank_columns(models, k)`; in-fold fill rule |
| `tests/test_context.py` | project | All failures kept, size respected, pass share correct, same seed gives same rows, ranking uses training input only, correction recovers a known rate |
| `scripts/experiments/kumo_prepare.py` | project | Per fold: columns, context tables, query table **without labels**, XGBoost with 100 columns scores; calls `assert_no_test` |
| `scripts/experiments/kumo_score.py` and its `.lock` | isolated | Inline metadata: SDM 0.4.0, torch 2.14.1 from the explicit `cu130` index, pandas, pyarrow. Reads tables, writes raw scores, timings and peak memory |
| `scripts/experiments/kumo_report.py` | project | Rule in the docstring; writes `docs/results/foundation_model.md` |
| `data/parquet/kumo/` | | Git-ignored tables and scores |

Update `PROGRESS.md`, roadmap section 5 and the 7.4 tick in `plan.md`.

Implementation notes:
- Reuse `src.model.working_model.fit`, `src.research.fold_data.load_fold`, `rolling_folds`, `odds_correction`, `boot_ap`, `summary`, `md_table`. `Id` stays in a separate key file and never enters a model table.
- Convert context draws and query rows to one `TableTensor` before splitting. NVIDIA warns that converting them separately can number categories differently and change predictions silently [S7].
- Declare `cat_*` as categorical and all other features as numerical explicitly; do not trust type inference for counts and the flag.
- Take the failure column of the output by name (`"1"`), not by position.
- Use `fit`, then `predict` in chunks, then `clear`, per draw.
- After the downloads set `HF_HUB_OFFLINE=1`. Use only the local SDM library, never the Client library with an endpoint, so no data leaves the machine.

## 7. Limits table: answers

Measured on 2026-12-26 with Kumo Tabular large, 100 columns and 8 draws, unless a row says otherwise.

| Question | Answer | Where |
|---|---|---|
| Which 60,000 rows? | All training failures plus random passes; 4.0% to 9.0% failures. One draw is not enough: single draws give PR-AUC 0.074 to 0.116, the average of eight 0.118 | [main](results/foundation_model.md) |
| Can probabilities be corrected? | Mostly. After the correction the mean prediction is close to the failure rate in block 1 (0.96% against 0.91%), and too high in blocks 2 and 4 (1.09% against 0.89%, 0.50% against 0.35%). In block 3 it is four times too high (1.22% against 0.31%), the XGBoost model 2.5 times (0.77%) | [main](results/foundation_model.md) |
| Which 100 columns? | The top 100 by XGBoost gain inside the fold. They are enough: XGBoost on them scores 0.1147, the XGBoost model with 767 columns 0.1116 | [main](results/foundation_model.md) |
| More than 100 columns? | They run, but do not help. Small model: 0.0936 with 415 to 448 columns, 0.0999 with 100 | [columns](results/foundation_model_columns.md) |
| Does the size of the model matter? | Yes. With the same 100 columns: large 0.1184, small 0.0999, better in 4 of 4 blocks | [columns](results/foundation_model_columns.md) |
| 80% to 99% missing cells? | No problem seen. On the same columns it is level with XGBoost (+0.0036, interval -0.0013 to +0.0084) | [main](results/foundation_model.md) |
| Later data? | Uneven. Better than the XGBoost model in blocks 2 and 4, worse in 1 and 3. In block 3 it keeps flagging parts from S24, whose burst of failures was over | [main](results/foundation_model.md), [stations](results/foundation_model_stations.md) |
| Single table? | Met: features are already joined per part | |
| Imbalance? | Works with all failures in the context. The cost with the alert rule is the same as for the XGBoost model (80.7% against 80.8%) | [main](results/foundation_model.md) |
| Hardware? | RTX 3060, natively on Windows. Up to 4.8 GiB of graphics memory; 37 s to read a context and 0.60 s per 1,000 parts and draw, 66 minutes for all four blocks. The XGBoost model scores 1.18 million parts in 20 s on the processor | [main](results/foundation_model.md) |
| Fast enough for a web service? | Yes for single parts: 0.11 s with one context, about 0.9 s with eight (calculated). It needs a graphics card with about 9.5 GiB free and about 5 minutes to start (calculated) | [columns](results/foundation_model_columns.md) |

## 8. What you must do or decide

1. **Approve the downloads:** 0.3 GB for stage A, then 2.8 GB for stage B only if A passes.
2. **Approve the rule in section 4** before stage C, including what GO means.
3. **Approve the isolated script environment** instead of `uv add`. No `pyproject.toml` edit is then needed.
4. Read OpenMDW-1.1; using the weights counts as accepting it [S8]. No Hugging Face login is needed.
5. Tell me when the GPU is free.
6. Commit when you want a dated record of the rule.

## 9. Fallbacks

1. **SDM fails on Windows, torch works: TabICLv2 through its own package** (`tabicl` 2.2.1, BSD-3-Clause, classifier weights 110 MB [S18]). It needs torch 2.2 or later and no NVIDIA library, uses the same context-and-query idea, and Kumo's training schedule resembles it, so the prepared tables, rule and report stay the same. Its Windows support, speed and memory on this card were not checked. Name the model clearly in the report; it then answers "does an open tabular foundation model beat the XGBoost model?", not "does Kumo?".
2. **CUDA torch fails on Windows: WSL2.** Ubuntu-22.04 is installed. This means a second set of downloads (Linux torch wheel 529 MB plus separate NVIDIA libraries of unknown size). Ask before starting.
3. **Neither works in the time box:** record a no-go on feasibility and continue with 8.1.

**Kumo Relational is out.** It is not nearly free: the related tables must be built by hand, with availability times, and its graph sampler `pyg-lib` is marked Linux-only in SDM's test extras [S12].

## 10. Not verified

- SDM 0.4.0 on Windows. The only Windows report used 0.2.1.
- Speed and memory on an RTX 3060, including my factor of 3 against the A10G.
- Exact wheel sizes at pytorch.org. The index shows none; 1.9 GB and 2.4 GB come from a mirror's rounded listing. Byte-exact weight sizes were not available either.
- Resolution of the script's dependencies (no resolver run).
- The minimum driver version for CUDA 13.0 (from memory).
- That query rows never influence each other. The paper says training rows never attend to test rows; stage A checks the rest.
- How well the correction in 2.5 works for this model.
- Most web pages were read through a summarising fetch tool, so check exact wording before quoting. I read the relevant sections of the paper directly.

## Sources

- [S1] CI workflow: https://raw.githubusercontent.com/NVIDIA/structured-data-models/main/.github/workflows/test.yml
- [S2] Third-party Windows run: https://github.com/noyonahmedjoy/Kumo-Tabular
- [S3] Paper: https://arxiv.org/pdf/2611.23001
- [S4] Model page: https://docs.nvidia.com/sdgm/structured-data-models/models/kumo-tabular
- [S5] Client limits: https://docs.nvidia.com/sdgm/client/kumo-tabular/user-guide/configure-and-scale/limits
- [S6] SDM guide: https://docs.nvidia.com/sdgm/structured-data-models/guides/kumo-tabular and API: https://nvidia.github.io/structured-data-models/api/generated/sdm.models.KumoTabular
- [S7] Best practices: https://docs.nvidia.com/sdgm/structured-data-models/best-practices/kumo-tabular
- [S8] Weights licence: https://huggingface.co/nvidia/Kumo-Tabular/raw/main/LICENSE
- [S9] Library repo: https://github.com/NVIDIA/structured-data-models
- [S10] Installation: https://docs.nvidia.com/sdgm/structured-data-models/installation
- [S11] PyPI: https://pypi.org/pypi/structured-data-models/json
- [S12] Project file: https://raw.githubusercontent.com/NVIDIA/structured-data-models/v0.4.0/pyproject.toml
- [S13] uv scripts: https://docs.astral.sh/uv/guides/scripts/
- [S14] Weight sizes: https://docs.nvidia.com/sdgm/structured-data-models/gpu-sizing and https://huggingface.co/nvidia/Kumo-Tabular/tree/main
- [S15] Wheel sizes: https://mirrors.aliyun.com/pytorch-wheels/cu130/ and https://mirrors.aliyun.com/pytorch-wheels/cu126/ ; official index: https://download.pytorch.org/whl/cu130/torch/
- [S16] Benchmarks: https://docs.nvidia.com/sdgm/structured-data-models/kumo-tabular-benchmarks
- [S17] `offload`: https://nvidia.github.io/structured-data-models/api/generated/sdm.models.ICLModel.html
- [S18] TabICL: https://pypi.org/pypi/tabicl/json and https://huggingface.co/jingang/TabICL/tree/main

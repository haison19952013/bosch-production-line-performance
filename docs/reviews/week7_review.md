# Week 7 review

Use this to check week 7 yourself: what exists, what the numbers are, what you should be able to explain without notes, and what is still open. Plan reference: week 7 in [plan.md](../plan.md). Subtasks 7.1 to 7.4, 7.6 and 7.7 are done. Subtask 7.5, a detailed document comparing the XGBoost model and the NVIDIA model, is drafted but not finished, so week 7 is not closed yet.

**Note (24 Dec 2026):** week 8.1 changed the settings of the XGBoost model and its alert rule, and the reports linked below were run again. The numbers in this sheet describe the XGBoost model as it was in week 7, except those of 7.4, which was run on 26 Dec 2026 against the new XGBoost model. The reports of that time are in git at `20e3e80`.

Do the toy demo in section 5 before you read questions 6 to 8 in section 4, because they give away what it should show.

## 1. The "done when" check

| The plan says | Status |
|---|---|
| Describe one case where built-in importance gave the wrong picture | Done. `L3_S32_F3850` is 2nd by average gain and 766th of 767 by permutation |
| Show how many of the top 20 features survive across folds | Done. 2 by permutation, 5 by SHAP, 5 by average gain, 10 by total gain |
| The training regime and the alert rule are chosen on the folds and recorded | Done, in [PROGRESS.md](../../PROGRESS.md) |
| The foundation-model note answers the limits table one by one | Done, in the [plan for 7.4](../foundation_model_plan.md), section 7 |

## 2. Deliverables

| Subtask | Where | Check |
|---|---|---|
| 7.1 Training regime | [training_regime.md](../results/training_regime.md), [raw_columns_retest.md](../results/raw_columns_retest.md), [timing_retest.md](../results/timing_retest.md) | Rules written before each run |
| New Kaggle files | [kaggle_submission_v2.md](../results/kaggle_submission_v2.md), [with timing](../results/kaggle_submission_v2_timing.md) | Submitted, scores in section 3 |
| 7.2 Alert rule under drift | [src/model/operating_point.py](../../src/model/operating_point.py), [operating_point.md](../results/operating_point.md) | Chosen by the worst block |
| 7.3 Importance and stability | [src/research/importance.py](../../src/research/importance.py), [importance_stability.md](../results/importance_stability.md), [s38_copies.md](../results/s38_copies.md) | The fast evaluator equals XGBoost in the tests |
| 7.3 Note for a process engineer | [station_note.md](../station_note.md) | No causes claimed |
| 7.4 NVIDIA comparison | [plan and limits table](../foundation_model_plan.md), [result](../results/foundation_model.md), [more columns, time and memory](../results/foundation_model_columns.md), [stations](../results/foundation_model_stations.md) | Rule approved and committed before the run |
| 7.5 Detailed comparison document | [model_comparison.md](../model_comparison.md), [model_overlap.md](../results/model_overlap.md) | **Draft.** Your review is missing |
| 7.7 Three steps to improve the XGBoost model | [fewer columns](../results/fewer_columns.md), [recent normal value](../results/recent_normal.md), [failures the XGBoost model misses](../results/failure_groups.md), [forest scores](../results/forest_scores.md), [significant samples](../results/significant_samples.md) | Every rule committed before its run |
| 7.6 New name | [config.json](../../config.json), [PROGRESS.md](../../PROGRESS.md) | Same predictions as before for all 1,183,748 Kaggle parts |
| Toy demo with two correlated features | **Not done. Yours to do.** | Section 5 |
| Interview answer | **Not done. Yours to do.** | Section 5 |

74 tests passed at the end of 7.3.

## 3. Key numbers

**The XGBoost model at the end of week 7** has 767 columns: the route flag, the route counts, 13 categorical columns and 702 raw numeric columns. It uses 10% of the passes and all failures, 200 trees, learning rate 0.05 and depth 3, and averages three seeds.

On the rolling folds (567,917 parts, 3,500 failures, prevalence 0.616%):

| Model | PR-AUC | Recall at 1% alerts | Recall at 3% alerts | Cost against flagging nothing |
|---|---|---|---|---|
| The XGBoost model after week 6 | 0.0608 | 0.162 | 0.188 | 87.1% |
| The XGBoost model with the new training setting | 0.0789 | 0.182 | 0.209 | 84.2% |
| The XGBoost model with the raw columns back (**end of week 7**) | 0.0880 | 0.211 | 0.236 | 81.1% |

PR-AUC of that XGBoost model per block: 0.1146, 0.0917, 0.0918 and 0.0789.

| Decision (7.1) | Result |
|---|---|
| All passes instead of 10%? | No. 0.0776 against 0.0789, at about 9 times the work |
| Early stopping? | No. Unstable: it stops after 1 to 185 trees |
| Route failure rate as a feature? | No. -0.0005 (interval -0.0024 to +0.0019) |
| 702 raw columns? | Yes. +0.0091 (+0.0033 to +0.0152), better in 3 of 4 blocks |
| 109 timing columns? | No. +0.0018 (+0.0004 to +0.0034), but recall at 3% alerts falls slightly |

**Alert rule (7.2):** flag a part when its corrected probability is at least 1.96% (10/510). It has the lowest cost in the worst block (86.2%) and overall (81.1%). It flags 0.52% of the parts, finds 20.2% of the failures, and 24.0% of the flagged parts fail.

**Kaggle MCC** (late submissions, an external check only):

| File | Private | Public |
|---|---|---|
| Week 6 XGBoost model, MCC-best threshold | 0.190 | 0.175 |
| New XGBoost model, cost rule | 0.222 | 0.213 |
| New XGBoost model with timing, cost rule | 0.223 | 0.213 |
| Neighbour model (record copies, benchmark only) | 0.237 | 0.244 |

**Stations (7.3):**

| Finding | Number |
|---|---|
| Special route (S32 without S33) | 0.5% of the parts, 17.2% of the failures |
| Same route, code T2 or T4, not at S38 | 42.0% fail (495 of 1,179) |
| Same route, measured at S38 | 0.6% fail (2 of 336), but 98.8% are second records of an earlier part |
| Parts flagged mainly because of S24 | 21%, 11% and 3% fail in blocks 2, 3 and 4 |

**NVIDIA Kumo Tabular (7.4, against the XGBoost model of week 8.1):**

| Model | PR-AUC | Better than the XGBoost model in | Recall at 3% alerts | Cost against flagging nothing |
|---|---|---|---|---|
| XGBoost model, 767 columns | 0.1116 | | 0.241 | 80.8% |
| XGBoost, 100 columns | 0.1147 | 4 of 4 blocks | 0.244 | 80.9% |
| Kumo large, 100 columns | 0.1184 | 2 of 4 blocks | 0.238 | 80.7% |
| Kumo small, 100 columns | 0.0999 | 2 of 4 blocks | 0.228 | 80.7% |
| Kumo small, up to 500 columns | 0.0936 | 0 of 4 blocks | 0.224 | 80.8% |

Decision: **no-go**. Two of the three conditions of the rule failed.

**Three steps to improve the XGBoost model (7.7, each version tested once on the four blocks):**

| Version | PR-AUC | Not worse than the XGBoost model in | Recall at 3% alerts | Cost against flagging nothing |
|---|---|---|---|---|
| XGBoost model | 0.1116 | | 0.241 | 80.8% |
| Step 1: 25 columns | 0.1115 | 2 of 4 blocks | 0.230 | 80.4% |
| Step 2b: distance to the recent normal value | 0.1118 | 2 of 4 blocks | 0.245 | 80.6% |
| Step 2c: Isolation Forest scores | 0.1109 | 1 of 4 blocks | 0.237 | 80.7% |
| Step 3: 5 random passes per failure, noisy failures count half | 0.0975 | 0 of 4 blocks | 0.236 | 81.0% |

Decision: **the XGBoost model is unchanged**. No version passed the rule.

## 4. Be able to explain, without notes

1. **Why did more, but shallower and slower trees help?** The default (100 trees of depth 6, learning rate 0.3) fits the few, heavily weighted failures too closely. 200 trees of depth 3 with learning rate 0.05 raised PR-AUC from 0.063 to 0.079 on the same columns. (The overfitting reading is likely, not tested.)
2. **Why do the raw columns help now, when week 6 dropped them?** They were judged under the poor default setting. A feature test is only as good as the training setting behind it.
3. **Where does 1.96% come from?** A false alarm costs 10 and a missed failure 500, so flagging pays off from 10/(10 + 500). It needs calibrated probabilities, which is why the odds are corrected after downsampling.
4. **Why not simply flag the top 3%?** A fixed budget keeps inspecting when failures become rare. In block 3 it saved almost nothing (97.6%).
5. **Why did following the recent failure rate not help?** Labels arrive late, so the rate lags behind the real one. **Changed in week 8.1:** with the new model settings, the rule that follows the recent rate won, and it is the rule in use.
6. **How can gain mislead?** It is measured on the training data and counts how useful a split looked there. `L3_S32_F3850` looked 2nd best but changes nothing on later parts.
7. **How can SHAP mislead?** Average SHAP rewards columns that move every score a little. S29 and S30 lead by SHAP, yet shuffling both costs nothing. It also hides S38, which matters a lot for few parts.
8. **How can permutation mislead?** Shuffling the route flag costs 0.037, but refitting without it costs nothing: other columns hold the same information. Permutation asks what this fitted model uses, not what is needed.
9. **Is the instability only noise?** No. Two folds share fewer top-20 columns than two seeds of one fold (6.3 against 11.6 by permutation), so part of it comes from time.
10. **Is S38 a sign of a good part?** No. Its records are nearly all second records, and 145 of the 169 first records with a known result had failed. It looks like rework or a retest, which is not proven.
11. **Is the model good?** Better, still limited. It finds 1 failure in 5 and saves 19% of the cost of flagging nothing. Thresholds are within 1 point of the best possible in hindsight, so only a better ranking can improve it. **Final test, week 8:** 1 failure in 9 and 9% of the cost.
12. **How can Kumo predict without being trained on our data?** It was trained once, on made-up tables. At prediction time it reads 60,000 of our parts with their results (the context) and compares new parts with them. No weights change.
13. **Its PR-AUC is higher. Why a no-go?** The gain comes from two blocks and turns into a loss in the other two. If whole periods are resampled the interval contains 0. It catches no more failures at 3% alerts and saves no cost.
14. **Why average eight draws?** Each draw sees all failures but only 7% to 16% of the passes. Single draws range from 0.074 to 0.116; the average reaches 0.118.
15. **Why did more columns not help Kumo?** The extra columns were ranked lower, they did not help XGBoost either, and Kumo was pretrained on at most 100 columns. (Which of these matters most was not tested.)
16. **Why does every version in step 3 have a control?** Adding hard passes also adds passes. Only a comparison with the same number of random passes shows whether choosing them helped. It did not: better in 3 of 6 rounds, worse in 3.
17. **Why did step 3 look good while choosing and then lose in all four blocks?** It was chosen on the last 15% of the training parts, a short time with few failures. The gain there (+0.0065) did not carry over to later parts (-0.0140).

## 5. To do and record (yours)

- **Toy demo (the plan's practice item):** make a small dataset with two correlated features where only one drives the label. Compute gain, permutation and SHAP, and show where they disagree. Then drop one feature, refit and compare. Together with the station summary, this completes the plan's interpretation notebook.
- **Interview, aloud, about 2 minutes:** "How do you determine feature importance, and what are its limits?" Suggested order: the three measures and what each one asks, one Bosch example where each misled, the refit check, stability over time, and importance is not cause.
- **Plan materials:** the scikit-learn page on permutation importance and the SHAP introduction. Tick them in the sheet when read.
- **Google Sheet:** mark 7.1 to 7.4, 7.6 and 7.7, and add 7.5.
- **Review** the draft of 7.5.

## 6. Things that went wrong or surprised us

- The week 6 decision to drop the raw columns was wrong and was reversed.
- "More passes is worse" was blamed on the raw columns. It comes from the default XGBoost setting.
- With a fixed seed, XGBoost still gives different scores for a different number of threads (block 4: 0.076 to 0.082). `n_jobs` is now fixed at 5.
- S38 looked like the best news in the data until it was checked against the record copies from week 6.
- The first importance run took 9 minutes. The final one takes about 6, with the same numbers and more analyses.
- Kumo's one draw in block 3 scored 0.017. It was not a bug: it kept flagging parts from S24 after the burst of failures there had ended.
- NVIDIA's preparation rotates three ways of scaling numbers over the members of an ensemble. With one member per draw it would always have used the first; this was found and fixed before any score was seen.
- Kumo scored 0.276 on Kaggle (private MCC) against 0.248 for the XGBoost model, but 62% of the parts that only Kumo flags have a copy that failed in the training data. The gain comes largely from copies, not from better prediction.

## 7. Open items and caveats

- **7.4** tested one setting of the large model. The columns were ranked by XGBoost, which favours XGBoost. Kumo Relational was not tried.
- **Fewer columns:** XGBoost with the 100 best columns per fold is slightly better than the XGBoost model (+0.0032, 4 of 4 blocks) at about the same cost. It was seen in a side comparison, not chosen by a rule.
- **Significant samples (7.7, step 3):** hard passes were compared with random ones only on the last 15% of the training parts, never on the four blocks. The XGBoost model got its 33 passes per failure from those blocks (week 8.1), so they favour the XGBoost model.
- **S38 (decided and done in week 8):** part of the gain (0.0134 PR-AUC) comes from recognizing repeat records, so the final test was also run without its four columns. The cost did not change. PR-AUC fell from 0.0301 to 0.0278 for the model trained once (interval contains 0) and from 0.0313 to 0.0258 for the one retrained at every batch (interval -0.0101 to -0.0016, so a real loss there).
- **Raw column list:** it was chosen by fill rate, without labels, on a window that overlaps blocks 1 and 2 and part of block 3. The effect is probably small, but was not measured.
- **Depth 3** was the shallowest depth tested. Week 8.1 searched depths 1 to 6 and chose 4.
- **Probabilities of flagged parts are too low:** 5% to 10% predicted, 15% to 38% observed. Show them as a rank.
- **Workload:** the rule flags about 16 to 400 parts per batch of 14,200.
- **Intervals** of 7.1 to 7.3 resample parts only. The time-block version exists since 7.4 (`time_block_interval`).
- The alert rule depends on the assumed cost ratio of 1:50.
- Our test split was not read in week 7. The final test (8.3) was run once on 27 Dec 2026, see the [week 8 review](week8_review.md).

## 8. Rebuild from scratch

```
uv sync
uv run python src/build.py                                         # skips files that exist
uv run python scripts/experiments/training_regime.py               # about 11 minutes
uv run python scripts/experiments/raw_columns_retest.py
uv run python scripts/experiments/timing_retest.py
uv run python scripts/experiments/kaggle_submission_v2.py          # add "timing" for the second version
uv run python scripts/experiments/operating_point.py               # writes the scores the next two need
uv run python scripts/experiments/importance_stability.py          # about 6 minutes
uv run python scripts/experiments/s38_copies.py
uv run python scripts/experiments/kumo_prepare.py --columns 100    # 7.4; again with --columns 500
uv run --script scripts/experiments/kumo_score.py run --size large --draws 8                  # 66 minutes, graphics card
uv run --script scripts/experiments/kumo_score.py run --size small --draws 8 --columns 100    # 20 minutes
uv run --script scripts/experiments/kumo_score.py run --size small --draws 8 --columns 500    # 72 minutes
uv run --script scripts/experiments/kumo_score.py online --size large                         # 1 minute; again with small
uv run python scripts/experiments/kumo_report.py --size large --draws 8
uv run python scripts/experiments/kumo_columns.py
uv run python scripts/experiments/kumo_stations.py prepare         # then kumo_score.py stations, then report
uv run python scripts/experiments/kumo_submission.py prepare       # Kaggle file; its docstring lists the next two steps
uv run python scripts/experiments/model_overlap.py                 # 7.5, under a minute
uv run python scripts/experiments/fewer_columns.py                 # 7.7, about 6 minutes
uv run python scripts/experiments/recent_normal.py differences     # 7.7, once; then again with choose
uv run python scripts/experiments/failure_groups.py                # 7.7, about 1 minute
uv run python scripts/experiments/forest_scores.py                 # 7.7, about 8 minutes
uv run python scripts/experiments/significant_samples.py           # 7.7, about 40 minutes
uv run pytest
```

`operating_point.py` and `importance_stability.py` now use the settings of week 8, so they give the week 8 numbers. The week 7 reports are in git at `20e3e80`.

The first run of `kumo_score.py` downloads about 3 GB into the caches of uv and Hugging Face.

`src/build.py` needs the raw CSV files converted first (`--from-csv`).

## 9. Ready for week 8 if

- You can answer section 4 aloud, and the interview answer is recorded.
- You can say why gain, SHAP and permutation disagree on S29, S30 and the route flag.
- 7.4 has a go or no-go (done: no-go), and the 7.5 document is written.

# docs

| Folder or file | What it holds | Written by |
|---|---|---|
| [plan.md](plan.md) | The 24-week plan (static copy of the Google Sheet) | you |
| [validation_report.md](validation_report.md) | Week 6 deliverable: the same model under random, stratified, single-cut and rolling splits, selection leakage, a leaked encoding, the record-copy leak, and what a Kaggle submission would score | by hand, from the results |
| [roadmap.md](roadmap.md) | The revised plan from week 6 (2026-12-20): two targets, decisions, test rules, work packages, foundation-model comparison, product design | by hand (Claude, with two Opus advisors) |
| [advisors/](advisors/) | The two advisor reports behind the roadmap ([model](advisors/model.md), [product](advisors/mlops.md)) and the first plan, now superseded | working drafts |
| [station_note.md](station_note.md) | Week 7: one page for a process engineer on which stations the model relies on, and what the data cannot say | by hand, from the results |
| [foundation_model_plan.md](foundation_model_plan.md) | Week 7.4: plan for comparing NVIDIA Kumo Tabular with the working model, with the answered limits table. Done 26 Dec 2026, no-go ([result](results/foundation_model.md), [columns, time and memory](results/foundation_model_columns.md), [stations](results/foundation_model_stations.md)) | drafted by a research subagent |
| [model_comparison.md](model_comparison.md) | Week 7.5: The XGBoost model against NVIDIA Kumo Tabular, for ML practitioners who do not know this project (draft) | by hand, from the results |
| [case_study.md](case_study.md) | Week 8.4: one page for a portfolio, for people who do not know the project (draft) | by hand |
| [model_card.md](model_card.md) | Week 8.4: what the model in use does, how well, and when not to use it (draft) | by hand |
| [final_evaluation_protocol.md](final_evaluation_protocol.md) | Week 8.3: what the final test measures and what may be concluded, written before the run ([result](results/final_test.md), [rehearsal](results/final_test_rehearsal.md)) | by hand |
| [architecture.md](architecture.md) | Week 8c: how the model is trained, saved, served and tested, for engineers new to the repository | by hand |
| [metric_rationale.md](metric_rationale.md) | Why PR-AUC, MCC, recall at an alert rate and cost (week 2 deliverable) | by hand |
| [data/](data/) | What the data is: [description](data/data_description.md), [dictionary](data/data_dictionary.md), [numeric profile](data/profile_numeric.md), [leakage risks](data/leakage_risks.md), [selected columns](data/selected_columns.csv) | by hand, or by a script (dictionary, profile, selected columns) |
| [results/](results/) | Numbers and figures from experiments: baselines, prevalence experiment, station and timing features, route analysis. Regenerate by running the script named at the top of each file. | scripts, do not edit by hand |
| [reviews/](reviews/) | One self-review sheet per week: [week 1](reviews/week1_review.md), [week 2](reviews/week2_review.md), [week 3](reviews/week3_review.md), [week 4](reviews/week4_review.md), [week 5](reviews/week5_review.md), [week 6](reviews/week6_review.md), [week 7](reviews/week7_review.md), [week 8](reviews/week8_review.md), [week 8b](reviews/week8b_review.md), [week 8c](reviews/week8c_review.md), [week 8d](reviews/week8d_review.md) | by hand |

Decisions and the progress log are in [../PROGRESS.md](../PROGRESS.md).

Data and feature files in `data/parquet/` are rebuilt with `uv run python src/build.py` (`--list` shows the steps); each report in `results/` names the script that wrote it.

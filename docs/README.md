# docs

| Folder or file | What it holds | Written by |
|---|---|---|
| [plan.md](plan.md) | The 24-week plan (static copy of the Google Sheet) | you |
| [validation_report.md](validation_report.md) | Week 6 deliverable: the same model under random, stratified, single-cut and rolling splits, selection leakage, a leaked encoding, the record-copy leak, and what a Kaggle submission would score | by hand, from the results |
| [roadmap.md](roadmap.md) | The revised plan from week 6 (2026-12-20): two targets, decisions, test rules, work packages, foundation-model comparison, product design | by hand (Claude, with two Opus advisors) |
| [advisors/](advisors/) | The two advisor reports behind the roadmap ([model](advisors/model.md), [product](advisors/mlops.md)) and the first plan, now superseded | working drafts |
| [metric_rationale.md](metric_rationale.md) | Why PR-AUC, MCC, recall at an alert rate and cost (week 2 deliverable) | by hand |
| [data/](data/) | What the data is: [description](data/data_description.md), [dictionary](data/data_dictionary.md), [numeric profile](data/profile_numeric.md), [leakage risks](data/leakage_risks.md), [selected columns](data/selected_columns.csv) | by hand, or by a script (dictionary, profile, selected columns) |
| [results/](results/) | Numbers and figures from experiments: baselines, prevalence experiment, station and timing features, route analysis. Regenerate by running the script named at the top of each file. | scripts, do not edit by hand |
| [reviews/](reviews/) | One self-review sheet per week: [week 1](reviews/week1_review.md), [week 2](reviews/week2_review.md), [week 3](reviews/week3_review.md), [week 4](reviews/week4_review.md), [week 5](reviews/week5_review.md), [week 6](reviews/week6_review.md) | by hand |

Decisions and the progress log are in [../PROGRESS.md](../PROGRESS.md).

Data and feature files in `data/parquet/` are rebuilt with `uv run python -m src.build` (`--list` shows the steps); each report in `results/` names the script that wrote it.

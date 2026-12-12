# Exercises

Hands-on guides for learning the topics this project needs. Each topic is a folder of short markdown files that tell you what to build, with hints and checks. You write the code yourself. The guides do not contain full solutions.

## Current topics

| Topic | Folder | What you practise | Plan week |
|---|---|---|---|
| DuckDB | [duckdb/](duckdb/README.md) | Syntax, window functions, and experiments showing why DuckDB suits wide, sparse tables | 1 to 5 |
| Metrics | [metrics/](metrics/README.md) | Build precision, recall, MCC, ROC and PR curves from scratch and explain them in plain English | 2 |
| XGBoost | [xgboost/](xgboost/README.md) | Decision tree, random forest, gradient boosting and XGBoost-style trees in NumPy only | 3 |

## How to work through a topic

1. Open the topic's `README.md` and follow its order.
2. Create `exercises/<topic>/work/` and put your own code there. Run it with `uv run python exercises/<topic>/work/<file>.py`.
3. Do each task before opening its hints.
4. Run the check at the end of the task. If it fails, find out why before moving on.
5. Write the "say it in plain English" answer. If you cannot write it simply, you have not finished the task.
6. One git branch per topic or exercise, merged into `main` with `--no-ff`, as in [CLAUDE.md](../CLAUDE.md).

## How to create a new exercise

Use this when a new topic shows up in the plan (for example SQL windows, calibration, a leakage lab, SHAP, drift checks, Spark, MLflow).

### 1. Pick one learning goal

Write it as "after this you can explain and do X". Good: "build a precision-recall curve from scratch and say what one point on it means". Too wide: "learn evaluation".

Take topics from [plan.md](../docs/plan.md): the theory and practice lines of each week, the interview self-test questions, and the gaps your own review notes name (for example the "Things that went wrong" section of a weekly review).

### 2. Choose the data

- **Synthetic first.** It runs anywhere, needs no download (the network is poor), and you control the truth, so you can see whether your code is right.
- Make the data show the effect you want to learn. To learn why PR-AUC matters, hold the signal fixed and change only the prevalence.
- Use real project data (the Bosch Parquet files) only as a last step, and only for what the synthetic data cannot show.
- Keep it small: every run under about a minute and under 4 GB RAM.

### 3. Build up in small steps

Each step adds one idea to the previous one, for example decision tree, then random forest, then gradient boosting, then XGBoost-style trees. A learner who is stuck should be able to say which step they are on.

### 4. Make every task checkable

A task is finished when something outside your own opinion says so:
- **Compare with a trusted library.** Your from-scratch function matches scikit-learn or XGBoost to a stated tolerance on a given seed.
- **A known property.** A random scorer's PR-AUC equals the prevalence. Probabilities sum to 1.
- **A predicted result.** Write your prediction first, run the experiment, then compare.

State tolerances and expected values as ranges where seeds or machines matter.

### 5. Ask for plain English

End each file with a prompt to write two or three sentences as you would say them in an interview. The plan's self-test questions are good prompts.

### 6. Verify before you publish

Every code snippet, number and "expected result" in a guide must have been run by whoever wrote it. Write your own reference solution in a scratch folder, check that each check is achievable, and do not commit the solution. If a claim cannot be reproduced, remove it.

## File template

````markdown
# NN. Title

**Goal:** one sentence: after this you can ...
**Time:** about X minutes
**Setup:** what to import, which seed and parameters

## The idea
A short plain explanation. Formulas in simple text or `$...$`.

## Tasks
1. Do this. (State the function name or output you should produce.)
2. Then this.

<details><summary>Hint for task 1</summary>
...
</details>

## Check
Your result should satisfy ... (tolerance, range or property).

## Say it in plain English
Write two or three sentences, as you would say them to a process engineer or an interviewer.

## Common mistakes
- ...
````

## Conventions

- Folder names are lower case, one per topic. Files are numbered `01_...md`, `02_...md` in the order to do them.
- A topic's `README.md` gives the order, the setup, time estimates and a list of what you will be able to explain afterwards.
- Plain, direct English. Short sentences. Sentence-case headings. No invented URLs: name a documentation page instead.
- Your code lives in `exercises/<topic>/work/` and generated data in `exercises/<topic>/work/data/` (`data/` and `*.parquet` are git-ignored). Plots go in `exercises/<topic>/work/figures/`.
- From-scratch exercises do not import from `src/`. At the end you can compare with it.

## Quality checklist

Before a topic is done:
- [ ] One clear learning goal per file.
- [ ] Runs on synthetic data with no download.
- [ ] Every task has a check that does not depend on opinion.
- [ ] Every snippet and expected number was run by the author.
- [ ] No full solution in the guide.
- [ ] A plain-English prompt at the end of each file.
- [ ] Tells the learner where to put code and how to run it.

## Asking an agent to draft a topic

An agent can draft a topic, but only if it is told to verify. Give it this brief and fill in the angle brackets:

```
Write a hands-on learning guide on <topic> as markdown files in exercises/<topic>/.
Learner: <background>. They learn by implementing; give tasks, hints and checks, not full solutions.
Content: <list of numbered files and what each covers>.
Rules: synthetic data only; run every snippet and measure every claimed number in a scratch
folder outside the repo; state tolerances and ranges; no full solutions anywhere in the repo;
follow the file template in exercises/README.md. Report what you verified, what you removed,
and caveats.
```

Then read the result yourself. Do each exercise once as a learner would, because a guide is only right if someone can follow it.

## Topics that could come next

From the plan; add them when the week arrives.

| Topic | Exercise idea | Plan week |
|---|---|---|
| Leakage lab | Select the top 50 columns on all data, then validate, and measure the inflation against selecting inside train | 6 |
| Importance | Gain, permutation and SHAP on two correlated features, and where they disagree | 7 |
| Splits | Random, stratified and time-ordered splits on a drifting synthetic series | 6 |
| Calibration | Class weights and downsampling versus predicted probabilities, reliability curves | 4 |
| Bootstrap intervals | Resample parts or time blocks for PR-AUC and MCC | 8 |
| Window features | Per-entity rolling features in DuckDB or Spark, with a parity test against pandas | 5, 10 |
| Drift | PSI and KS on injected shift, and choosing thresholds | 15 |
| MLflow and tests | Log runs, write pytest tests for features and metrics | 11, 12 |

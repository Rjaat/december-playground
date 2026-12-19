# December Playground — employee attrition

> **Resume here (any machine):** read [STATE.md](STATE.md) and do the first
> unchecked item under *Plan*. Rebuild steps, verified numbers, decision rules
> and the data/file map all live there.

As of December 19, our best public score is **0.83887** with a public blend corrected using our local tree ensemble. Our independently trained ensemble reached **0.83737**. See [experiments and credits](EXPERIMENTS.md) for reproduction steps and validation limits.

Competition https://www.kaggle.com/competitions/playground-series-s6e12

The account already has a December 4 LightGBM submission scoring 0.83675 public. This project establishes a reproducible local comparison. It predicts the probability of attrition using native categorical LightGBM features, early stopping and a stratified 20% holdout. The ID column is excluded.

Create a virtual environment, install requirements.txt and download competition data into data/. Run python train.py. Results and predictions are written to outputs/. A single holdout provides an initial estimate. Use cross-validation before selecting a final model.

No new submission is made by the training script. This competition awards swag, not cash.

Initial local holdout ROC AUC was 0.835447 on 139,938 rows, with 404 boosting rounds. This is a local estimate, not a new public leaderboard score. Predictions were generated without submitting.

## Five-fold comparison

Run python improve.py to compare shallow LightGBM and CatBoost on the same five stratified folds. Outputs include per-fold held-out probabilities and test probabilities under outputs/improve. The script reports AUC for five blend weights and writes an equal-weight candidate. Weight comparisons reuse validation folds, so gains need confirmation and are subject to selection bias. The original single holdout uses different rows and is not directly comparable to these folds.

A complete run can take substantial CPU time. requirements.lock records the local environment.

First paired fold results: shallow LightGBM 0.835512, CatBoost 0.836031 and 75% CatBoost blend 0.836168. The preliminary single-fold blend was submitted as 59927540. Its weight was selected on this fold, so the gain is exploratory. Rebuild with python blend.py.

Run python feature_experiment.py for a paired ablation of seven numeric ratios and workload differences on the same five folds. These are hypotheses until the saved validation results show a consistent gain.

Submission 59927540 scored 0.83697 public, an improvement of 0.00022 over 0.83675. Remaining fold and feature runs are still pending.

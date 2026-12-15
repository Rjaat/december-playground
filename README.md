# December Playground — employee attrition

Competition https://www.kaggle.com/competitions/playground-series-s6e12

The account already has a December 4 LightGBM submission scoring 0.83675 public. This project establishes a reproducible local comparison. It predicts the probability of attrition using native categorical LightGBM features, early stopping and a stratified 20% holdout. The ID column is excluded.

Create a virtual environment, install requirements.txt and download competition data into data/. Run python train.py. Results and predictions are written to outputs/. A single holdout provides an initial estimate. Use cross-validation before selecting a final model.

No new submission is made by the training script. This competition awards swag, not cash.

Initial local holdout ROC AUC was 0.835447 on 139,938 rows, with 404 boosting rounds. This is a local estimate, not a new public leaderboard score. Predictions were generated without submitting.

## Five-fold comparison

Run python improve.py to compare shallow LightGBM and CatBoost on the same five stratified folds. Outputs include per-fold held-out probabilities and test probabilities under outputs/improve. The script reports AUC for five blend weights and writes an equal-weight candidate. Weight comparisons reuse validation folds, so gains need confirmation and are subject to selection bias. The original single holdout uses different rows and is not directly comparable to these folds.

A complete run can take substantial CPU time. requirements.lock records the local environment.

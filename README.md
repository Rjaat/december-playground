# December Playground — employee attrition

Competition https://www.kaggle.com/competitions/playground-series-s6e12

The account already has a December 4 LightGBM submission scoring 0.83675 public. This project establishes a reproducible local comparison. It predicts the probability of attrition using native categorical LightGBM features, early stopping and a stratified 20% holdout. The ID column is excluded.

Create a virtual environment, install requirements.txt and download competition data into data/. Run python train.py. Results and predictions are written to outputs/. A single holdout provides an initial estimate. Use cross-validation before selecting a final model.

No new submission is made by the training script. This competition awards swag, not cash.

Initial local holdout ROC AUC was 0.835447 on 139,938 rows, with 404 boosting rounds. This is a local estimate, not a new public leaderboard score. Predictions were generated without submitting.

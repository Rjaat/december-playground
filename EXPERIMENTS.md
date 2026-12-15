# Experiment results

Current public best is 0.83697 from preliminary fold0 CatBoost/LightGBM blend, submission 59927540.

The seven-feature ablation reduced shallow LightGBM AUC by 0.000194 on fold0 and 0.000112 on fold1. Other feature folds are still running.

The five-fold spline additive model scored mean fold AUC 0.832330. On fold0, adding 10% spline reduced blend AUC from 0.836168 to 0.836070. Higher weights hurt more. Excluded from submissions.

These experiments do not show a path to top three yet. Complete CatBoost OOF results before choosing the next ensemble.

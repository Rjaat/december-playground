"""Stratified validation for employee attrition."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from lightgbm import LGBMClassifier, early_stopping
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

def run():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    sample = pd.read_csv("data/sample_submission.csv")
    y = train.pop("attrition").map({"No": 0, "Yes": 1})
    assert y.notna().all()
    train = train.drop(columns="id")
    test = test.drop(columns="id")
    for c in train.select_dtypes(include=["object"]).columns:
        categories = pd.Index(train[c].dropna().unique())
        train[c] = pd.Categorical(train[c], categories=categories)
        test[c] = pd.Categorical(test[c], categories=categories)
    fit, valid = train_test_split(np.arange(len(train)), test_size=.2, stratify=y, random_state=42)
    model = LGBMClassifier(n_estimators=2000, learning_rate=.04, num_leaves=31,
                           colsample_bytree=.85, reg_lambda=5, verbosity=-1, n_jobs=4)
    model.fit(train.iloc[fit], y.iloc[fit], eval_set=[(train.iloc[valid], y.iloc[valid])],
              callbacks=[early_stopping(80, verbose=False)])
    score = roc_auc_score(y.iloc[valid], model.predict_proba(train.iloc[valid])[:, 1])
    report = {"holdout_auc": score, "best_iteration": model.best_iteration_, "seed": 42,
              "train_rows": len(fit), "validation_rows": len(valid)}
    print(report, flush=True)
    model.set_params(n_estimators=model.best_iteration_)
    model.fit(train, y)
    prediction = model.predict_proba(test)[:, 1]
    assert np.isfinite(prediction).all() and ((prediction>=0)&(prediction<=1)).all()
    assert len(sample) == len(prediction)
    sample["attrition"] = prediction
    Path("outputs").mkdir(exist_ok=True)
    sample.to_csv("outputs/submission.csv", index=False)
    Path("outputs/metrics.json").write_text(json.dumps(report, indent=2))
if __name__ == "__main__":
    run()

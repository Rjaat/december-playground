"""Blend Georgy Mamarin's stack133 with a cross-fitted Dimitrios Tsiakoulias bank."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

dt = Path("data/dt")
gm = Path("data/public-bank")
out = Path("outputs")
out.mkdir(exist_ok=True)
train = pd.read_csv("data/train.csv", usecols=["id", "attrition"])
sample = pd.read_csv("data/sample_submission.csv")
y = train.attrition.eq("Yes").to_numpy()
np.testing.assert_array_equal(sample.id, pd.read_csv("data/test.csv", usecols=["id"]).id)


def aligned(path, ids):
    frame = pd.read_parquet(path)
    assert ids.is_unique and frame.id.is_unique and len(frame) == len(ids)
    return frame.set_index("id").loc[ids]


a = aligned(dt / "oof_predictions.parquet", train.id)
b = aligned(dt / "test_predictions.parquet", sample.id)
np.testing.assert_array_equal(a.attrition, y)
np.testing.assert_array_equal(a.fold, np.load(dt / "folds.npy"))
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y))
for k, (_, valid) in enumerate(folds):
    np.testing.assert_array_equal(np.flatnonzero(a.fold == k), valid)
cols = pd.read_csv(dt / "members.csv").model_id.tolist()
assert len(cols) == len(set(cols)) == 26 and set(cols) == set(b.columns)


def logits(values):
    p = np.asarray(values, dtype=float)
    assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
    return logit(p.clip(1e-7, 1 - 1e-7))


x, test = logits(a[cols]), logits(b[cols])
base = aligned(gm / "stack133_oof.parquet", train.id).filter(like="nested_seed")
assert base.shape[1] == 3 and np.isfinite(base.values).all()
z = logits(expit(base.values).mean(axis=1))
zt = logits(aligned(gm / "stack133_test.parquet", sample.id).stack133)
oof = np.empty(len(y))
for fit, valid in folds:
    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=0.01, solver="newton-cholesky", tol=1e-7))
    model.fit(x[fit], y[fit])
    oof[valid] = model.decision_function(x[valid])
test_scores = model.fit(x, y).decision_function(test)
report = {}
for w in [0, .25, .5, .75, 1]:
    score = (1-w)*z + w*oof
    report[w] = dict(auc=roc_auc_score(y, score), folds=[
        roc_auc_score(y[v], score[v]) for _, v in folds])
    print(w, report[w], flush=True)
    if w == .5 and all(np.array(report[w]["folds"]) > report[0]["folds"]):
        sample["attrition"] = expit((zt + test_scores)/2)
        assert sample.attrition.between(0, 1).all()
        sample.to_csv(out / "cross-bank-half.csv", index=False)
(out / "cross-bank.json").write_text(json.dumps(report, indent=2))
np.savez(out / "cross-bank.npz", ids=train.id, score=(z + oof)/2,
         test_ids=sample.id, test_score=(zt + test_scores)/2)

"""Cross-fit a single correction to normalized ranks on each training split."""
from pathlib import Path
import json
from hashlib import sha256

import numpy as np
import pandas as pd
from scipy.special import ndtri, expit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

out = Path("outputs")
ref = np.load(out/"incumbent.npz")
y, z, test, folds = (ref[c] for c in ("y", "z", "test", "folds"))
train = pd.read_csv("data/train.csv", usecols=["id", "attrition"])
sample = pd.read_csv("data/sample_submission.csv")
np.testing.assert_array_equal(train.id, ref["ids"])
np.testing.assert_array_equal(sample.id, ref["test_ids"])
np.testing.assert_array_equal(train.attrition.eq("Yes"), y)
np.testing.assert_allclose(expit(test), pd.read_csv(out/"local-disagreement.csv").attrition)
assert round(roc_auc_score(y,z), 9) == 0.837872681
results = {}


def normal(values):
    assert np.isfinite(values).all()
    return ndtri((rankdata(values) - .5)/len(values))


def evaluate(name, a, b):
    assert a.shape == z.shape and b.shape == test.shape
    oof = np.empty_like(z)
    gains, weights = [], []
    for k in range(5):
        fit = folds != k
        val = ~fit
        diff = normal(a[fit])-normal(z[fit])
        p = expit(z[fit])
        # One penalized Newton step. Delta is measured in normalized rank units.
        w = np.sum(diff*(y[fit]-p))/(500 + np.sum(diff**2*p*(1-p)))
        weights.append(w)
        oof[val] = z[val]+w*(normal(a[val])-normal(z[val]))
        gains.append(roc_auc_score(y[val],oof[val])-roc_auc_score(y[val],z[val]))
    auc = roc_auc_score(y,oof)
    results[name] = dict(auc=auc, gains=gains, weights=weights, standalone=roc_auc_score(y,a))
    print(name, results[name], flush=True)
    if min(gains)>0 and auc>roc_auc_score(y,z):
        pred = test+np.mean(weights)*(normal(b)-normal(test))
        assert np.isfinite(pred).all()
        sample.assign(attrition=expit(pred)).to_csv(out/f"rank-{name}.csv",index=False)


if __name__ == "__main__":
    for split, digest in [
        ("oof", "a1c30a002543748332f662444951edbb44f3bd0aabd94905f2e21c24ae6801e6"),
        ("test", "6c00cc883f0b9f917bdc7890866ea3585ef8591f89a5755d28f848126b0856e3"),
    ]:
        path = Path(f"data/dt/{split}_predictions.parquet")
        assert sha256(path.read_bytes()).hexdigest() == digest
    cols = pd.read_csv("data/dt/members.csv").model_id
    cols = list(cols[cols.str.contains("_r1b_")])
    a = pd.read_parquet("data/dt/oof_predictions.parquet",columns=["id","fold","attrition",*cols])
    b = pd.read_parquet("data/dt/test_predictions.parquet",columns=["id",*cols])
    np.testing.assert_array_equal(a.id,train.id)
    np.testing.assert_array_equal(b.id,sample.id)
    np.testing.assert_array_equal(a.fold,folds)
    np.testing.assert_array_equal(a.attrition,y)
    evaluate("sequence",np.mean([normal(a[c]) for c in cols],axis=0),
             np.mean([normal(b[c]) for c in cols],axis=0))
    for folder in ("nn", "nn-local"):
        artifact = out/folder/"interactions.npz"
        if not artifact.exists():
            continue
        model = np.load(artifact)
        for key in ["ids","test_ids"]:
            np.testing.assert_array_equal(model[key],ref[key])
        np.testing.assert_array_equal(model["labels"],y)
        evaluate(folder,model["oof"],model["test"])
    (out/"rank-screen.json").write_text(json.dumps(results,indent=2))

"""Compare shared and burnout-specific rank weights with identical inputs."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from rank_screen import folds, train, sample, y, z, test, normal, out
from evaluate_hybrid import load

def inputs():
    raw = pd.concat([pd.read_csv(f"data/{part}.csv",usecols=["id","burnout_score"])
                     for part in ("train","test")],ignore_index=True)
    np.testing.assert_array_equal(raw.id,np.r_[train.id,sample.id])
    assert raw.burnout_score.notna().all()
    group = np.digitize(raw.burnout_score,[3.,5.])
    specialist = np.empty(len(y))
    future = np.zeros(len(test))
    for k in range(5):
        with np.load(out/f"specialists-v1/fold{k}.npz") as f:
            v = f["val"]
            np.testing.assert_array_equal(v,np.flatnonzero(folds==k))
            np.testing.assert_array_equal(f["test_ids"],sample.id)
            specialist[v] = f["burnout"][:len(v)]
            future += f["burnout"][len(v):]/5
    a,b = load("hybrid")
    stack = np.load("data/super-bank/stack/stack_oof_logit.npy")
    stack_test = np.load("data/super-bank/stack/stack_test_logit.npy")
    np.testing.assert_allclose(expit(stack_test.astype(float)),
                               pd.read_csv(out/"super-only.csv").attrition,atol=1e-6)
    return group,np.column_stack([specialist,a,stack,z]),np.column_stack([future,b,stack_test,test])


def design(matrix):
    ranks = np.column_stack([normal(c) for c in matrix.T])
    return ranks[:,:-1]-ranks[:,[-1]]


def compare(groups,x,t):
    pred = test.copy()
    oof = z.copy()
    g,gt = groups[:len(y)],groups[len(y):]
    future = design(t)
    gains = []
    for k in range(5):
        fit = folds!=k
        val = ~fit
        a,b = design(x[fit]),design(x[val])
        p = expit(z[fit])
        for j in np.unique(g):
            mask = g[fit]==j
            d = a[mask]
            h = d.T @ (d*(p[mask]*(1-p[mask]))[:,None])
            coef = np.linalg.solve(h+500*np.eye(d.shape[1]),d.T@(y[fit][mask]-p[mask]))
            oof[val & (g==j)] += b[g[val]==j]@coef
            pred[gt==j] += future[gt==j]@coef/5
        gains.append(roc_auc_score(y[val],oof[val])-roc_auc_score(y[val],z[val]))
    return dict(auc=roc_auc_score(y,oof),gains=gains),pred


if __name__=="__main__":
    group,x,t = inputs()
    results = {}
    for name,keys in [("shared",np.zeros_like(group)),("burnout",group)]:
        report,pred = compare(keys,x,t)
        results[name] = report
        print(name,report)
        if min(report["gains"])>0 and report["auc"]>roc_auc_score(y,z):
            assert np.isfinite(pred).all()
            sample.assign(attrition=expit(pred)).to_csv(out/f"group-{name}.csv",index=False)
    (out/"group-weights.json").write_text(json.dumps(results,indent=2))

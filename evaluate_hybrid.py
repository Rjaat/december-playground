"""Paired hybrid-vs-generative ablation and cross-fitted rank contrast."""
import json
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from evaluate_random import combine
from evaluate_generative import screen
from rank_screen import folds, normal, out, sample, test, y, z


def load(folder):
    models = {i:np.load(out/f"{folder}/seed-{i}.npz") for i in (73,137)}
    return combine(models)


def contrast(a,b,old,old_test,name="hybrid-contrast"):
    # Isolate the ranking change relative to a matched control.
    oof = z.copy()
    weights, gains = [], []
    for k in range(5):
        fit = folds!=k
        v = ~fit
        d = normal(a[fit])-normal(old[fit])
        p = expit(z[fit])
        weight = (d @ (y[fit]-p))/(500 + np.sum(d*d*p*(1-p)))
        weights.append(float(weight))
        oof[v] += weight*(normal(a[v])-normal(old[v]))
        gains.append(roc_auc_score(y[v],oof[v])-roc_auc_score(y[v],z[v]))
    auc = roc_auc_score(y,oof)
    eligible = bool(min(gains)>0 and auc>roc_auc_score(y,z))
    if eligible:
        pred = test+np.mean(weights)*(normal(b)-normal(old_test))
        assert np.isfinite(pred).all()
        sample.assign(attrition=expit(pred)).to_csv(out/f"{name}.csv",index=False)
    return dict(auc=auc,weights=weights,gains=gains,eligible=eligible)


if __name__ == "__main__":
    a,b = load("hybrid")
    old,old_test = load("random")
    report = {"direct":screen("hybrid",a,b),"contrast":contrast(a,b,old,old_test),
              "previous":roc_auc_score(y,old),
              "standalone_gains":[roc_auc_score(y[v],a[v])-roc_auc_score(y[v],old[v])
                                  for v in (folds==k for k in range(5))]}
    (out/"hybrid-report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

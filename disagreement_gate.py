"""Test whether relative model quality changes with risk and stack disagreement."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from rank_screen import folds, normal, out, sample, test, train, y, z

net = np.load(out/"nn/interactions.npz")
np.testing.assert_array_equal(net["ids"], train.id)
np.testing.assert_array_equal(net["labels"], y)
np.testing.assert_array_equal(net["test_ids"], sample.id)
cross = np.load(out/"cross-bank.npz")
part = pd.read_csv("data/series/part4_stack_p4_oof.csv")
np.testing.assert_array_equal(part.id, train.id)
np.testing.assert_array_equal(cross["ids"], train.id)
base = (2*logit(part.oof.to_numpy()) + cross["score"])/3
stack = np.load("data/super-bank/stack/stack_oof_logit.npy").astype(float)
stack_test = np.load("data/super-bank/stack/stack_test_logit.npy").astype(float)
series = pd.read_csv(out/"series-blend.csv")
np.testing.assert_array_equal(series.id, sample.id)
base_test = logit(series.attrition.to_numpy())
np.testing.assert_allclose(expit((stack_test+base_test)/2), pd.read_csv(out/"half-super.csv").attrition)


def design(current, first, second, neural):
    gap = second-first
    risk = 2*expit(current)-1
    disagreement = np.tanh(abs(gap)/.1)
    d = normal(neural)-normal(current)
    return np.column_stack([gap, gap*risk, gap*disagreement, d, d*risk, d*disagreement])


def run(name, width):
    oof = z.copy()
    pred = test.copy()
    gains = []
    future = design(test,base_test,stack_test,net["test"])[:,:width]
    for k in range(5):
        fit = folds != k
        val = ~fit
        def features(mask):
            return design(z[mask],base[mask],stack[mask],net["oof"][mask])[:,:width]
        a = features(fit)
        p = expit(z[fit])
        # One regularized Newton update about the fixed incumbent.
        h = a.T @ (a*(p*(1-p))[:,None])
        coef = np.linalg.solve(h+500*np.eye(width),a.T @ (y[fit]-p))
        oof[val] += features(val) @ coef
        pred += future @ coef/5
        gains.append(roc_auc_score(y[val],oof[val])-roc_auc_score(y[val],z[val]))
    auc = roc_auc_score(y,oof)
    result = dict(auc=auc,gains=gains)
    print(name, result, flush=True)
    if min(gains)>0 and auc>roc_auc_score(y,z):
        assert np.isfinite(pred).all()
        sample.assign(attrition=expit(pred)).to_csv(out/f"{name}.csv",index=False)
    return result


if __name__ == "__main__":
    results = {name:run(name,width) for name,width in
               [("stack-gate",3),("neural-gate",6)]}
    (out/"disagreement-gate.json").write_text(json.dumps(results,indent=2))

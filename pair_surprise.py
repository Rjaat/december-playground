"""Unlabelled pair frequencies as a cross-fitted correction for synthetic rows."""
from itertools import combinations
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from rank_screen import train, sample, y, z, test, folds, out

frame = pd.concat([pd.read_csv(f"data/{p}.csv").drop(columns="attrition", errors="ignore")
                   for p in ("train", "test")], ignore_index=True)
np.testing.assert_array_equal(frame.pop("id"), np.r_[train.id,sample.id])
assert not frame.isna().any().any()
codes = [pd.factorize(frame[c])[0].astype("int32") for c in frame]
counts = [np.bincount(a)[a].astype("float32")-1 for a in codes]
# Leave the row itself out of all joint and marginal counts.
surprise = np.zeros((len(frame), len(codes)), dtype="float32")
for i,j in combinations(range(len(codes)),2):
    key = codes[i]*(1+codes[j].max())+codes[j]
    expected = counts[i]*counts[j]/(len(frame)-1)
    actual = np.bincount(key)[key].astype("float32")-1
    lift = np.log((actual+10)/(expected+10))
    surprise[:,i] += lift
    surprise[:,j] += lift

x = surprise[:len(y)]
oof = z.copy()
pred = test.copy()
gains = []
for k in range(5):
    fit = folds != k
    val = ~fit
    scaler = StandardScaler().fit(x[fit])
    a = scaler.transform(x[fit]).astype(float)
    p = expit(z[fit])
    h = a.T @ (a*(p*(1-p))[:,None])
    coef = np.linalg.solve(h+50000*np.eye(a.shape[1]),a.T @ (y[fit]-p))
    oof[val] += scaler.transform(x[val]) @ coef
    pred += scaler.transform(surprise[len(y):]) @ coef/5
    gains.append(roc_auc_score(y[val],oof[val])-roc_auc_score(y[val],z[val]))
auc = roc_auc_score(y,oof)
report = dict(auc=auc, gains=gains)
print(report)
(out/"pair-surprise.json").write_text(json.dumps(report, indent=2))
if min(gains)>0 and auc>roc_auc_score(y,z):
    assert np.isfinite(pred).all()
    sample.assign(attrition=expit(pred)).to_csv(out/"pair-surprise.csv",index=False)

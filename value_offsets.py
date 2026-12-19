"""Check residual risk by exact value with a fixed shrinkage prior."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from rank_screen import train, sample, y, z, test, folds, out

df = pd.concat([pd.read_csv(f"data/{p}.csv").drop(columns="attrition", errors="ignore")
                for p in ("train", "test")], ignore_index=True)
np.testing.assert_array_equal(df.pop("id"), np.r_[train.id,sample.id])
assert not df.isna().any().any()
p = expit(z)
adjust = np.zeros(len(df))
for col in df:
    code, levels = pd.factorize(df[col])
    observed = code[:len(y)]
    for k in range(5):
        fit = folds != k
        val = np.flatnonzero(~fit)
        den = np.bincount(observed[fit], weights=(p*(1-p))[fit], minlength=len(levels))
        num = np.bincount(observed[fit], weights=(y-p)[fit], minlength=len(levels))
        # Approximate posterior log-odds shifts, prior SD 0.01 per value.
        effect = num/(10000+den)
        adjust[val] += effect[observed[val]]
        adjust[len(y):] += effect[code[len(y):]]/5
oof = z+adjust[:len(y)]
delta = [roc_auc_score(y[v],oof[v])-roc_auc_score(y[v],z[v])
         for v in (folds == i for i in range(5))]
auc = roc_auc_score(y,oof)
report = dict(auc=auc, gains=delta)
print(report)
(out/"value-offsets.json").write_text(json.dumps(report, indent=2))
if min(delta)>0 and auc>roc_auc_score(y,z):
    pred = expit(test+adjust[len(y):])
    assert np.isfinite(pred).all()
    sample.assign(attrition=pred).to_csv(out/"value-offsets.csv", index=False)

"""Test twice the incumbent's tree correction, preserving its fold-specific weights."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from rank_screen import folds, out, sample, test, train, y, z

cross = np.load(out/"cross-bank.npz")
part = pd.read_csv("data/series/part4_stack_p4_oof.csv")
np.testing.assert_array_equal(part.id, train.id)
np.testing.assert_array_equal(cross["ids"], train.id)
stack = np.load("data/super-bank/stack/stack_oof_logit.npy").astype(float)
base = ((2*logit(part.oof.to_numpy()) + cross["score"])/3 + stack)/2
half = pd.read_csv(out/"half-super.csv")
np.testing.assert_array_equal(half.id,sample.id)
assert round(roc_auc_score(y,base),6) == 0.837867
score = z + (z-base)
pred = test + (test-logit(half.attrition.to_numpy()))
gains = [roc_auc_score(y[v],score[v])-roc_auc_score(y[v],z[v])
         for v in (folds == k for k in range(5))]
auc = roc_auc_score(y,score)
result = dict(auc=auc,gains=gains)
print(result)
(out/"tree-strength.json").write_text(json.dumps(result,indent=2))
if min(gains)>0 and auc>roc_auc_score(y,z):
    assert np.isfinite(pred).all()
    sample.assign(attrition=expit(pred)).to_csv(out/"double-tree.csv",index=False)

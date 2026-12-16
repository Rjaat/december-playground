"""Compare matched OOF predictions before creating a GPU/CPU candidate."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

root=Path("outputs")
gpu=root/"xgb-v2/xgb"
xgb_prior=root/"xgb-v1/xgb"
regular=root/"gpu-v2/outputs/improve"
prior=root/"gpu-v1/outputs/improve"
y=pd.read_csv("data/train.csv",usecols=["attrition"]).attrition.map({"No":0,"Yes":1}).to_numpy()
oofs={w: np.full(len(y),np.nan) for w in (0,.25,.5,.75,1)}
tests={w:[] for w in oofs}
fold_scores={w:[] for w in oofs}
for f in range(5):
    c=np.load(root/f"improve/cat-fold{f}.npz")
    l=np.load(root/f"improve/shallow-fold{f}.npz")
    g=np.load(gpu/f"fold{f}.npz")
    r=np.load(regular/f"cat-fold{f}.npz")
    previous=np.load(prior/f"cat-fold{f}.npz")
    old=np.load(xgb_prior/f"fold{f}.npz")
    idx=c["indices"]
    assert np.array_equal(old["indices"],idx)
    assert np.array_equal(idx, previous["indices"])
    assert np.array_equal(idx,l["indices"]) and np.array_equal(idx,g["indices"])
    for w in oofs:
        p=(1-w)*(.25*old["oof"]+.75*(.25*r["oof"]+.75*(.25*previous["oof"]+.5625*c["oof"]+.1875*l["oof"])))+w*g["oof"]
        oofs[w][idx]=p
        tests[w].append((1-w)*(.25*old["test"]+.75*(.25*r["test"]+.75*(.25*previous["test"]+.5625*c["test"]+.1875*l["test"])))+w*g["test"])
        fold_scores[w].append(roc_auc_score(y[idx],p))
report={str(w):dict(auc=roc_auc_score(y,p),fold_auc=fold_scores[w]) for w,p in oofs.items()}
print(json.dumps(report,indent=2))
(root/"xgb-v2-comparison.json").write_text(json.dumps(report,indent=2))
# Select using pooled OOF AUC. Report fold scores to expose inconsistent gains.
eligible = [w for w in oofs if np.all(np.asarray(fold_scores[w]) >= np.asarray(fold_scores[0]))]
best=max(eligible,key=lambda w: report[str(w)]["auc"])
s=pd.read_csv("data/sample_submission.csv")
assert s.id.equals(pd.read_csv("data/test.csv",usecols=["id"]).id) and s.id.is_unique
s["attrition"]=np.mean(tests[best],axis=0)
assert s.attrition.between(0,1).all()
s.to_csv(root/"xgb-v2-selected.csv",index=False)
print("Selected GPU weight",best)

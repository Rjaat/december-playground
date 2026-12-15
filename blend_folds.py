"""Average only paired completed folds with fixed 75/25 model weights."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

root=Path("outputs/improve")
y=pd.read_csv("data/train.csv",usecols=["attrition"]).attrition.map({"No":0,"Yes":1})
folds=[]
predictions=[]
report=[]
for fold in range(5):
    a=root/f"cat-fold{fold}.npz"
    b=root/f"shallow-fold{fold}.npz"
    if not (a.exists() and b.exists()):
        continue
    cat=np.load(a); tree=np.load(b)
    assert np.array_equal(cat["indices"],tree["indices"])
    idx=cat["indices"]
    p=.75*cat["oof"]+.25*tree["oof"]
    report.append(dict(fold=fold,baseline_auc=roc_auc_score(y.iloc[idx],tree["oof"]),
                       blend_auc=roc_auc_score(y.iloc[idx],p)))
    predictions.append(.75*cat["test"]+.25*tree["test"])
    folds.append(fold)
assert len(folds)>=2
sample=pd.read_csv("data/sample_submission.csv")
test=pd.read_csv("data/test.csv",usecols=["id"])
assert sample.id.equals(test.id) and sample.id.is_unique
sample["attrition"]=np.mean(predictions,axis=0)
assert sample.attrition.between(0,1).all()
path=Path(f"outputs/blend-{len(folds)}fold.csv")
sample.to_csv(path,index=False)
Path("outputs/blend-fold-report.json").write_text(json.dumps(report,indent=2))
print(report)
print(path)

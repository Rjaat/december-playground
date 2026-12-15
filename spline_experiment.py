"""Compare a regularized additive model against the tree ensemble."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

out=Path("outputs/spline")
out.mkdir(parents=True,exist_ok=True)
d=pd.read_csv("data/train.csv")
y=d.pop("attrition").map({"No":0,"Yes":1})
x=d.drop(columns="id")
test=pd.read_csv("data/test.csv").drop(columns="id")
cats=[c for c in x if pd.api.types.is_string_dtype(x[c])]
nums=[c for c in x if c not in cats]
for c in cats:
    x[c]=x[c].fillna("Missing").astype(str)
    test[c]=test[c].fillna("Missing").astype(str)
reports=[]
for fold,(fit,val) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(x,y)):
    transform=ColumnTransformer([
        ("numeric",make_pipeline(SplineTransformer(n_knots=5,degree=3,extrapolation="linear"),
                                 StandardScaler()),nums),
        ("categorical",OneHotEncoder(handle_unknown="ignore"),cats)])
    model=make_pipeline(transform,LogisticRegression(C=.1,max_iter=500,solver="lbfgs"))
    model.fit(x.iloc[fit],y.iloc[fit])
    p=model.predict_proba(x.iloc[val])[:,1]
    report={"fold":fold,"auc":roc_auc_score(y.iloc[val],p)}
    np.savez_compressed(out/f"fold{fold}.npz",indices=val,oof=p,test=model.predict_proba(test)[:,1])
    base=Path(f"outputs/improve/cat-fold{fold}.npz")
    if base.exists():
        a=np.load(base);b=np.load(f"outputs/improve/shallow-fold{fold}.npz")
        control=.75*a["oof"]+.25*b["oof"]
        assert np.array_equal(a["indices"],val)
        report["blend_control_auc"]=roc_auc_score(y.iloc[val],control)
        for w in (.1,.25,.5):
            report[f"spline_weight_{w}"]=roc_auc_score(y.iloc[val],(1-w)*control+w*p)
    print(report,flush=True)
    reports.append(report)
    (out/"metrics.json").write_text(json.dumps(reports,indent=2))

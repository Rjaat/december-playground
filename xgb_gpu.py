"""GPU XGBoost with the same five validation splits as prior experiments."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

data=Path("/kaggle/input/competitions/playground-series-s6e12")
out=Path("/kaggle/working/xgb")
out.mkdir(exist_ok=True)
d=pd.read_csv(data/"train.csv")
y=d.pop("attrition").map({"No":0,"Yes":1})
x=d.drop(columns="id")
test=pd.read_csv(data/"test.csv").drop(columns="id")
for c in x:
    if pd.api.types.is_string_dtype(x[c]):
        categories=x[c].dropna().unique()
        x[c]=pd.Categorical(x[c],categories=categories)
        test[c]=pd.Categorical(test[c],categories=categories)
reports=[]
preds=[]
for f,(fit,val) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(x,y)):
    model=XGBClassifier(n_estimators=4000,max_depth=4,learning_rate=.035,
                        min_child_weight=30,reg_lambda=10,subsample=.85,
                        colsample_bytree=.9,tree_method="hist",device="cuda",
                        enable_categorical=True,eval_metric="auc",
                        early_stopping_rounds=100,n_jobs=4,random_state=42)
    model.fit(x.iloc[fit],y.iloc[fit],eval_set=[(x.iloc[val],y.iloc[val])],verbose=250)
    p=model.predict_proba(x.iloc[val])[:,1]
    t=model.predict_proba(test)[:,1]
    np.savez_compressed(out/f"fold{f}.npz",indices=val,oof=p,test=t)
    report=dict(fold=f,auc=roc_auc_score(y.iloc[val],p),iteration=int(model.best_iteration))
    reports.append(report);preds.append(t)
    print(report,flush=True)
    (out/"metrics.json").write_text(json.dumps(reports,indent=2))
sample=pd.read_csv(data/"sample_submission.csv")
sample["attrition"]=np.mean(preds,axis=0)
sample.to_csv(out/"submission.csv",index=False)

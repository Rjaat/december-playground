"""Exploratory combination of attributed public stack and local ensemble."""
import runpy
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
state=runpy.run_path("compare_xgb_v2.py")
local=state["oofs"][.25]
train=pd.read_csv("data/train.csv",usecols=["id","attrition"])
public=pd.read_parquet("data/public-bank/stack133_oof.parquet")
assert public.id.is_unique and set(public.id)==set(train.id)
public=train[["id"]].merge(public,on="id",validate="one_to_one")
p=expit(public.filter(like="nested_seed").to_numpy()).mean(axis=1)
y=train.attrition.eq("Yes")
from sklearn.model_selection import StratifiedKFold
folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(local,y))
report={}
for w in (0,.05,.1,.2,.3,.5):
    pred=(1-w)*p+w*local
    report[str(w)]={"auc":roc_auc_score(y,pred),
                   "fold_auc":[roc_auc_score(y.iloc[v],pred[v]) for _,v in folds]}
print(json.dumps(report,indent=2))
Path("outputs/public-local-comparison.json").write_text(json.dumps(report,indent=2))

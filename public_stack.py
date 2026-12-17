"""Validate and reproduce Georgy Mamarin's Apache-2.0 public stack."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.special import expit
root=Path("data/public-bank")
train=pd.read_csv("data/train.csv",usecols=["id","attrition"])
test=pd.read_csv("data/test.csv",usecols=["id"])
oof=pd.read_parquet(root/"stack133_oof.parquet")
pred=pd.read_parquet(root/"stack133_test.parquet")
assert oof.id.is_unique and pred.id.is_unique
assert set(oof.id)==set(train.id) and set(pred.id)==set(test.id)
oof=train[["id"]].merge(oof,on="id",validate="one_to_one")
pred=test.merge(pred,on="id",validate="one_to_one")
p=expit(oof.filter(like="nested_seed").to_numpy()).mean(axis=1)
assert np.isfinite(p).all() and pred.stack133.between(0,1).all()
auc=roc_auc_score(train.attrition.eq("Yes"),p)
print("Public stack nested OOF AUC",auc)
pd.DataFrame({"id":pred.id,"attrition":pred.stack133}).to_csv("outputs/public-stack.csv",index=False)
Path("outputs/public-stack-audit.json").write_text(json.dumps({"nested_oof_auc":auc,"source":"georgymamarin/s6e12-oof-test-predictions-16-models-one-split","license":"Apache-2.0","independent_training":False},indent=2))

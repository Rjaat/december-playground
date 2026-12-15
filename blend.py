"""Rebuild the preliminary single-fold comparison submission."""
import numpy as np
import pandas as pd
a=np.load("outputs/improve/cat-fold0.npz")
b=np.load("outputs/improve/shallow-fold0.npz")
assert np.array_equal(a["indices"],b["indices"])
s=pd.read_csv("data/sample_submission.csv")
t=pd.read_csv("data/test.csv",usecols=["id"])
assert s.id.equals(t.id) and s.id.is_unique
s["attrition"]=.75*a["test"]+.25*b["test"]
assert s.attrition.between(0,1).all()
s.to_csv("outputs/blend-fold0.csv",index=False)

"""Check next2060's Apache 2.0 December bank against 60124142."""
from pathlib import Path
import json
from hashlib import sha256

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from rank_screen import train,sample,folds,y,z,test,out,normal
from evaluate_generative import screen
from evaluate_hybrid import contrast


def read(part,digest,ids):
    path = Path("data/next22")/f"base_{part}.csv"
    assert sha256(path.read_bytes()).hexdigest()==digest
    df = pd.read_csv(path)
    np.testing.assert_array_equal(df.pop("id"),ids)
    if part=="oof":
        np.testing.assert_array_equal(df.pop("fold"),folds)
    assert np.isfinite(df.values).all() and df.min().min()>=0 and df.max().max()<=1
    return df


def differences(frame,base):
    # The fixed-order bag stores ranks. Convert every input to a common scale.
    return np.column_stack([normal(frame[c]) for c in frame])-normal(base)[:,None]


def evaluate_bank(a,b):
    score = z.copy()
    pred = test.copy()
    gains = []
    weights = []
    future = differences(b,test)
    for k in range(5):
        fit = folds!=k
        val = ~fit
        x = differences(a.loc[fit],z[fit])
        p = expit(z[fit])
        h = x.T @ (x*(p*(1-p))[:,None])
        w = np.linalg.solve(h+500*np.eye(x.shape[1]),x.T@(y[fit]-p))
        weights.append(w.tolist())
        score[val] += differences(a.loc[val],z[val])@w
        pred += future@w/5
        gains.append(roc_auc_score(y[val],score[val])-roc_auc_score(y[val],z[val]))
    auc = roc_auc_score(y,score)
    eligible = min(gains)>0 and auc>roc_auc_score(y,z)
    if eligible:
        assert np.isfinite(pred).all()
        sample.assign(attrition=expit(pred)).to_csv(out/"next22-all.csv",index=False)
    return dict(auc=auc,gains=gains,weights=weights,eligible=bool(eligible))


def load_next():
    a = read("oof","0416bdaa18f35216e2d2be6c0dc068903d2543cb3f279f35f503dd7379c5765d",train.id)
    b = read("test","9ec0b5f1f2d35ea0bd1653adcd04182fa9a62aa0f5af5d125f98305d7d2eefd2",sample.id)
    assert a.columns.equals(b.columns) and len(a.columns)==5
    return a,b


if __name__ == "__main__":
    a,b = load_next()
    report = {"models":{c:roc_auc_score(y,a[c]) for c in a}}
    assert round(report["models"]["gentf_fixed_bag4"],5)==.83735
    report["fixed"] = screen("next22-fixed",a.gentf_fixed_bag4.to_numpy(),b.gentf_fixed_bag4.to_numpy())
    report["all"] = evaluate_bank(a,b)
    # Exploratory: GPT-2 had a positive coefficient on all five fits.
    report["gpt2"] = screen("next22-gpt2",a.gpt2.to_numpy(),b.gpt2.to_numpy())
    def peers(df):
        return np.mean([normal(df[c]) for c in df if c!="gpt2"],axis=0)
    report["contrast"] = contrast(a.gpt2.to_numpy(),b.gpt2.to_numpy(),
                                   peers(a),peers(b),"next22-contrast")
    print(report["contrast"])
    (out/"next22.json").write_text(json.dumps(report,indent=2))

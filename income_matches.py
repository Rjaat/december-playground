"""Check whether original HR rows with identical income explain synthetic errors."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from rank_screen import out, train, sample, folds, z, test, y


def features():
    source = Path("data/original/employee_attrition_hr_2026.csv")
    assert sha256(source.read_bytes()).hexdigest() == "46f96a32f09160995ab8e48e990f0d4716b9a00591d8092d1eff42fa2cf7b293"
    original = pd.read_csv(source).drop(columns="employee_id")
    target = original.pop("attrition").eq("Yes").to_numpy(dtype=float)
    x = pd.concat([pd.read_csv(f"data/{p}.csv").drop(columns="attrition",errors="ignore")
                   for p in ("train","test")],ignore_index=True)
    np.testing.assert_array_equal(x.pop("id"),np.r_[train.id,sample.id])
    assert x.merge(original,how="inner").empty
    pairs = x[["monthly_income"]].reset_index(names="row").merge(
        original[["monthly_income"]].reset_index(names="src"),on="monthly_income")
    i,j = pairs.row.to_numpy(),pairs.src.to_numpy()
    exact = np.zeros(len(i))
    proximity = np.zeros(len(i))
    context = np.zeros(len(i))
    for c in original.columns.drop("monthly_income"):
        a,b = x[c].to_numpy()[i],original[c].to_numpy()[j]
        if c in ("job_level","job_role","department","education_level"):
            context += a==b
        elif original[c].nunique()>=20:
            exact += a==b
            proximity += np.exp(-np.abs(a-b)/original[c].std())
    counts = np.bincount(i,minlength=len(x))
    def avg(v):
        return np.bincount(i,weights=v,minlength=len(x))/np.maximum(1,counts)
    centered = target[j]-target.mean()
    values = np.column_stack([counts==0, np.log1p(counts), avg(centered),
              avg(exact), avg(proximity), avg(context),
              avg(centered*exact), avg(centered*proximity), avg(centered*context)])
    stats = {"missing_train":float(np.mean(counts[:len(y)]==0)),
             "missing_test":float(np.mean(counts[len(y):]==0))}
    return values,stats


def screen(x,baseline,baseline_test):
    a,b = x[:len(y)],x[len(y):]
    oof = baseline.copy()
    pred = baseline_test.copy()
    gains = []
    for k in range(5):
        fit = folds!=k
        val = ~fit
        scaler = StandardScaler().fit(a[fit])
        design = scaler.transform(a[fit])
        p = expit(baseline[fit])
        h = design.T @ (design*(p*(1-p))[:,None])
        coef = np.linalg.solve(h+10000*np.eye(design.shape[1]),design.T @ (y[fit]-p))
        oof[val] += scaler.transform(a[val]) @ coef
        pred += scaler.transform(b) @ coef/5
        gains.append(roc_auc_score(y[val],oof[val])-roc_auc_score(y[val],baseline[val]))
    return dict(auc=roc_auc_score(y,oof),gains=gains),pred


if __name__ == "__main__":
    x,report = features()
    report["matches"],pred = screen(x,z,test)
    # Shuffle within income frequency groups to retain the missingness pattern.
    rng = np.random.default_rng(42)
    control = x.copy()
    for count in np.unique(x[:,1]):
        idx = np.flatnonzero(x[:,1]==count)
        control[idx] = x[rng.permutation(idx)]
    report["control"],_ = screen(control,z,test)
    print(report)
    (out/"income-matches.json").write_text(json.dumps(report,indent=2))
    if min(report["matches"]["gains"])>0 and report["matches"]["auc"]>max(
            roc_auc_score(y,z),report["control"]["auc"]):
        assert np.isfinite(pred).all()
        sample.assign(attrition=expit(pred)).to_csv(out/"income-matches.csv",index=False)

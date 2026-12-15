"""Paired feature ablation on the existing five-fold split."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier, early_stopping

def engineer(d):
    d = d.copy()
    d["income_per_level"] = d.monthly_income / (d.job_level + 1)
    d["income_per_experience"] = d.monthly_income / (d.total_working_years + 1)
    d["company_career_share"] = d.years_at_company / (d.total_working_years + 1)
    d["promotion_wait_share"] = d.years_since_promotion / (d.years_at_company + 1)
    d["workload"] = d.overtime_hours_per_week * (11 - d.work_life_balance_score)
    d["support_gap"] = d.burnout_score - d.manager_support_score
    d["engagement_gap"] = d.burnout_score - d.engagement_score
    return d

if __name__ == "__main__":
    out=Path("outputs/features")
    out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv("data/train.csv")
    y=d.pop("attrition").map({"No":0,"Yes":1})
    x=engineer(d.drop(columns="id"))
    test=engineer(pd.read_csv("data/test.csv").drop(columns="id"))
    for c in x:
        if pd.api.types.is_string_dtype(x[c]):
            levels=x[c].dropna().unique()
            x[c]=pd.Categorical(x[c],categories=levels)
            test[c]=pd.Categorical(test[c],categories=levels)
    reports=[]
    for fold,(fit,val) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(x,y)):
        model=LGBMClassifier(n_estimators=2500,learning_rate=.025,num_leaves=15,
                            max_depth=5,min_child_samples=150,reg_lambda=10,
                            verbosity=-1,n_jobs=2)
        model.fit(x.iloc[fit],y.iloc[fit],eval_set=[(x.iloc[val],y.iloc[val])],
                  callbacks=[early_stopping(100,verbose=False)])
        p=model.predict_proba(x.iloc[val])[:,1]
        basefile=Path(f"outputs/improve/shallow-fold{fold}.npz")
        report={"fold":fold,"auc":roc_auc_score(y.iloc[val],p)}
        if basefile.exists():
            b=np.load(basefile)
            assert np.array_equal(b["indices"],val)
            report["baseline_auc"]=roc_auc_score(y.iloc[val],b["oof"])
            report["delta"]=report["auc"]-report["baseline_auc"]
        reports.append(report)
        print(report,flush=True)
        np.savez_compressed(out/f"fold{fold}.npz",indices=val,oof=p,
                            test=model.predict_proba(test)[:,1])
        (out/"metrics.json").write_text(json.dumps(reports,indent=2))

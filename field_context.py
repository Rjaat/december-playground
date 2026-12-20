"""Class-conditional field sequences with count smoothing and matched shorter contexts."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from rank_screen import train, sample, folds, y, out
from evaluate_generative import screen
from evaluate_hybrid import contrast

# Domain ordering keeps related variables next to one another.
ORDER = """gender marital_status age education_level total_working_years
num_prior_companies years_at_company years_since_promotion job_level job_role
department monthly_income stock_option_level salary_hike_pct performance_rating
last_review_score training_hours uses_ai_tools_at_work perceived_ai_job_risk
work_mode commute_minutes business_travel_days_per_year overtime_hours_per_week
work_life_balance_score burnout_score engagement_score manager_support_score""".split()


def encode():
    frame = pd.concat([pd.read_csv(f"data/{p}.csv").drop(columns="attrition",errors="ignore")
                       for p in ("train","test")],ignore_index=True)
    np.testing.assert_array_equal(frame.pop("id"),np.r_[train.id,sample.id])
    assert set(frame)==set(ORDER) and len(set(ORDER))==len(ORDER)
    assert not frame.isna().any().any()
    codes = {}
    for c in frame:
        v = frame[c]
        if v.nunique()>25:
            v = pd.qcut(v,12,duplicates="drop",labels=False)
        codes[c] = pd.factorize(v,sort=True)[0].astype(np.int32)
    return codes, list(frame)


def conditional(codes, order, fit, predict, target, depth=4):
    # For each next field, use all successively longer suffixes of the prefix.
    # Each extra context contributes 100 pseudo-observations from its parent.
    scores = np.zeros((depth,len(predict)))
    for j,col in enumerate(order):
        values = codes[col]
        width = int(values.max())+1
        key = values.copy()
        size = width
        prior = np.full((2,len(predict)),1/width)
        for n in range(depth):
            if n and n<=j:
                context = codes[order[j-n]]
                key += size*context
                size *= int(context.max())+1
            if n<=j:
                counts = np.bincount(key[fit]+target[fit]*size,minlength=2*size).reshape(2,-1,width)
                total = counts.sum(axis=2)
                keys = key[predict]
                strength = width if n==0 else 100
                prior = (counts.reshape(2,-1)[:,keys]+strength*prior)/(total[:,keys//width]+strength)
            scores[n] += np.log(prior[1])-np.log(prior[0])
    return scores


def run():
    codes,raw = encode()
    orders = [raw,raw[::-1],ORDER,ORDER[::-1]]
    labels = y.astype(np.int32)
    oof = np.full((4,len(y)),np.nan)
    test = np.zeros((4,len(sample)))
    for k,(fit,v) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(y,y)):
        np.testing.assert_array_equal(v,np.flatnonzero(folds==k))
        path = out/f"field-context-v1-{k}.npz"
        if not path.exists():
            ids = np.r_[v,len(y)+np.arange(len(sample))]
            score = sum(conditional(codes,order,fit,ids,labels) for order in orders)/len(orders)
            np.savez(path,score=score,valid=v,test_ids=sample.id)
        with np.load(path) as saved:
            np.testing.assert_array_equal(saved["valid"],v)
            np.testing.assert_array_equal(saved["test_ids"],sample.id)
            score = saved["score"]
        assert np.isfinite(score).all()
        oof[:,v] = score[:,:len(v)]
        test += score[:,len(v):]/5
        print(k,[roc_auc_score(y[v],p[v]) for p in oof],flush=True)
    assert np.isfinite(oof).all()
    report = {"standalone":[roc_auc_score(y,p) for p in oof]}
    # Predefined equal log-likelihood average for triples and quadruples.
    a,b = oof[2:].mean(0),test[2:].mean(0)
    report["long"] = screen("field-context",a,b)
    report["increment"] = contrast(a,b,oof[1],test[1],"field-increment")
    (out/"field-context.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    run()

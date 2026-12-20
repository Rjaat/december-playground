"""Compare matched global and subgroup refinements on five held-out folds."""
import json
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from rank_screen import train, sample, folds, out, y
from evaluate_generative import screen
from evaluate_hybrid import contrast

cache = out/"specialists-v1"
cache.mkdir(exist_ok=True)
df = pd.read_csv("data/train.csv")
future = pd.read_csv("data/test.csv")
np.testing.assert_array_equal(train.id,df.pop("id"))
np.testing.assert_array_equal(sample.id,future.pop("id"))
np.testing.assert_array_equal(y,df.pop("attrition").eq("Yes"))
assert df.columns.equals(future.columns)
x = pd.concat([df,future],ignore_index=True)
assert not x.isna().any().any()
groups = {
    "global": np.zeros(len(x),dtype=int),
    "mode": x.work_mode.to_numpy(),
    "level": np.select([x.job_level<=2,x.job_level==3],[0,1],default=2),
    "burnout": np.select([x.burnout_score<3,x.burnout_score<5],[0,1],default=2),
}
cats = [c for c in x if not pd.api.types.is_numeric_dtype(x[c])]
for c in cats:
    x[c] = pd.factorize(x[c],sort=True)[0]
cat_idx = [x.columns.get_loc(c) for c in cats]
data = x.to_numpy(dtype=np.float32)
del x,df,future
params = dict(objective="binary",verbosity=-1,num_threads=4,seed=42,
              force_col_wise=True,max_bin=384,learning_rate=.07,
              num_leaves=9,min_data_in_leaf=250,lambda_l2=12)
def fit_model(ids, rounds, offset=None):
    options = dict(params)
    if offset is not None:
        options.update(num_leaves=5,learning_rate=.04,lambda_l2=30)
    dataset = lgb.Dataset(data[ids], label=y[ids], categorical_feature=cat_idx,
                          init_score=offset,free_raw_data=True)
    return lgb.train(options,dataset,num_boost_round=rounds)


def predict_fold(k,fit,val):
    predict = np.r_[val,np.arange(len(y),len(data))]
    base = fit_model(fit,420)
    margin = base.predict(data,raw_score=True,num_threads=4)
    predictions = {"base":margin[predict]}
    for name, group in groups.items():
        delta = np.full(len(predict),np.nan)
        for segment in np.unique(group[fit]):
            sub = fit[group[fit]==segment]
            mask = group[predict]==segment
            assert len(sub)>1000 and not np.isin(sub,val).any()
            learner = fit_model(sub,100,margin[sub])
            delta[mask] = learner.predict(data[predict[mask]],raw_score=True,num_threads=4)
        assert np.isfinite(delta).all()
        predictions[name] = margin[predict]+delta
    np.savez(cache/f"fold{k}.npz",val=val,test_ids=sample.id,**predictions)


if __name__ == "__main__":
    names = ["base",*groups]
    oof = {n:np.full(len(y),np.nan) for n in names}
    scores = {n:np.zeros(len(sample)) for n in names}
    for k,(fit,val) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(y,y)):
        np.testing.assert_array_equal(val,np.flatnonzero(folds==k))
        if not (cache/f"fold{k}.npz").exists():
            predict_fold(k,fit,val)
        with np.load(cache/f"fold{k}.npz") as f:
            np.testing.assert_array_equal(f["val"],val)
            np.testing.assert_array_equal(f["test_ids"],sample.id)
            for n in names:
                oof[n][val] = f[n][:len(val)]
                scores[n] += f[n][len(val):]/5
        print("fold",k,{n:roc_auc_score(y[val],oof[n][val]) for n in names},flush=True)
    for d in [oof,scores]:
        d["specialists"] = np.mean([d[n] for n in ("mode","level","burnout")],axis=0)
        assert all(np.isfinite(v).all() for v in d.values())
    report = {"standalone":{n:roc_auc_score(y,v) for n,v in oof.items()}}
    report["specialist_minus_global"] = [
        roc_auc_score(y[v],oof["specialists"][v])-roc_auc_score(y[v],oof["global"][v])
        for v in (folds==k for k in range(5))]
    for n in ("global","specialists"):
        report[n] = screen("refine-"+n,oof[n],scores[n])
    report["contrast"] = contrast(oof["specialists"],scores["specialists"],
                                  oof["global"],scores["global"],"specialist-contrast")
    # Exploratory follow-up chosen after seeing the first three standalone folds.
    report["burnout_screen"] = screen("refine-burnout",oof["burnout"],scores["burnout"])
    report["burnout_contrast"] = contrast(oof["burnout"],scores["burnout"],
                                          oof["global"],scores["global"],"burnout-contrast")
    (out/"specialists.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

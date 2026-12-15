"""Compare models on identical stratified folds, retaining OOF predictions."""
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier, early_stopping
from catboost import CatBoostClassifier

parser = argparse.ArgumentParser()
parser.add_argument("--folds", type=int, default=5)
parser.add_argument("--limit", type=int, default=5)
args = parser.parse_args()
out = Path("outputs/improve")
out.mkdir(parents=True, exist_ok=True)
d = pd.read_csv("data/train.csv")
y = d.pop("attrition").map({"No":0,"Yes":1})
x = d.drop(columns="id")
test = pd.read_csv("data/test.csv").drop(columns="id")
cats = [c for c in x if pd.api.types.is_string_dtype(x[c])]
for c in cats:
    x[c] = x[c].fillna("Missing").astype(str)
    test[c] = test[c].fillna("Missing").astype(str)
raw = x.copy()
raw_test = test.copy()
for c in cats:
    levels = x[c].unique()
    x[c] = pd.Categorical(x[c], categories=levels)
    test[c] = pd.Categorical(test[c], categories=levels)
oof = {n: np.full(len(y), np.nan) for n in ("shallow", "cat")}
preds = {n: [] for n in oof}
reports = []
for fold, (fit, val) in enumerate(StratifiedKFold(args.folds, shuffle=True, random_state=42).split(x, y)):
    if fold >= args.limit:
        break
    models = {
        "shallow": LGBMClassifier(n_estimators=2500, learning_rate=.025, num_leaves=15,
                                  max_depth=5, min_child_samples=150, reg_lambda=10,
                                  verbosity=-1, n_jobs=4),
        "cat": CatBoostClassifier(iterations=1800, depth=5, learning_rate=.045,
                                  l2_leaf_reg=5, loss_function="Logloss", eval_metric="AUC",
                                  thread_count=4, random_seed=42, verbose=False,
                                  allow_writing_files=False)
    }
    for name, model in models.items():
        cache = out/f"{name}-fold{fold}.npz"
        if cache.exists():
            saved = np.load(cache)
            if not np.array_equal(saved["indices"], val):
                raise ValueError("Cached fold indices differ")
            oof[name][val] = saved["oof"]
            preds[name].append(saved["test"])
            report = dict(fold=fold, model=name,
                          auc=roc_auc_score(y.iloc[val], saved["oof"]))
            reports.append(report)
            print({**report, "cached": True}, flush=True)
            continue
        xx, tt = (raw, raw_test) if name=="cat" else (x,test)
        if name == "cat":
            model.fit(xx.iloc[fit], y.iloc[fit], cat_features=cats,
                      eval_set=(xx.iloc[val],y.iloc[val]), early_stopping_rounds=100)
        else:
            model.fit(xx.iloc[fit],y.iloc[fit],eval_set=[(xx.iloc[val],y.iloc[val])],
                      callbacks=[early_stopping(100,verbose=False)])
        oof[name][val] = model.predict_proba(xx.iloc[val])[:,1]
        preds[name].append(model.predict_proba(tt)[:,1])
        report = dict(fold=fold, model=name, auc=roc_auc_score(y.iloc[val],oof[name][val]))
        reports.append(report)
        print(report,flush=True)
        np.savez_compressed(out/f"{name}-fold{fold}.npz", indices=val, oof=oof[name][val],
                            test=preds[name][-1])
    mask = np.isfinite(oof["cat"]) & np.isfinite(oof["shallow"])
    for w in (0,.25,.5,.75,1):
        score=roc_auc_score(y[mask], w*oof["cat"][mask]+(1-w)*oof["shallow"][mask])
        print(dict(completed_folds=fold+1,cat_weight=w,auc=score),flush=True)
    (out/"metrics.json").write_text(json.dumps(reports,indent=2))
sample=pd.read_csv("data/sample_submission.csv")
sample["attrition"] = .5*np.mean(preds["cat"],axis=0)+.5*np.mean(preds["shallow"],axis=0)
assert sample.attrition.between(0,1).all() and sample.id.is_unique
sample.to_csv(out/"submission.csv",index=False)

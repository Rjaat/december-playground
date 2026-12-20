"""Evaluate one local prediction at a time with the published nested stack."""
import hashlib
import importlib.util
import json
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
from scipy.special import logit
from rank_screen import folds, out, ref, train, sample, y, z

root = Path("data/full-bank")
def verify(path, digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path

# Only import the reviewed Dec 17 version of dariushafshar's helper.
verify(root/"load_bank.py","ebd0f6ceb3d49533e4ef9969e7296f86c767dfa370ff0a96424c938843fe816d")
spec = importlib.util.spec_from_file_location("bank",root/"load_bank.py")
bank = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bank)
np.testing.assert_array_equal(bank.shared_folds(),folds)
np.testing.assert_array_equal(train.id,np.arange(len(y)))
np.testing.assert_array_equal(sample.id,len(y)+np.arange(len(sample)))
verify(root/"stack/stack_oof_logit.npy","b7ed3028059cf7f5c9f596388dec2780dab661e16a2512c9a504abab32a3b089")
verify(root/"stack/stack_test_logit.npy","10110998581e5a73cf93c00f5626e47323406fb5f28d429f28dcf133e4931ab4")
base_oof = np.load(root/"stack/stack_oof_logit.npy").astype(float)
base_test = np.load(root/"stack/stack_test_logit.npy").astype(float)
base = dict(auc=bank.auc(y,base_oof),fold_aucs=bank.fold_aucs(y,base_oof,folds))
assert round(base["auc"],6)==0.837836

# Predictions, not labels, are added to the stack. Verify local fold consistency.
for k in range(5):
    for parent in ["improve","gpu-v2/outputs/improve"]:
        cache = np.load(out/f"{parent}/cat-fold{k}.npz")
        np.testing.assert_array_equal(cache["indices"],np.flatnonzero(folds==k))
state = runpy.run_path("compare_xgb_v2.py")
np.testing.assert_array_equal(state["y"],y)
tree = (logit(state["oofs"][.25]),logit(np.mean(state["tests"][.25],axis=0)))
del state
from evaluate_random import combine
random_net = combine({i:np.load(out/f"random/seed-{i}.npz") for i in (73,137)})
verify(root/"members.csv","a2849534067a91ac2d02d580b08e4a0e964ef62030afff151a214ac6b89bf20f")
names,O,T,info = bank.load_bank()
for row in info.itertuples():
    verify(root/"oof"/(row.name+".npy"),row.sha256_oof)
    verify(root/"test"/(row.name+".npy"),row.sha256_test)
assert len(set(names)) == len(names) == 393
assert np.isfinite(O).all() and np.isfinite(T).all()
report = {"baseline":base["auc"]}
print("Loaded",O.shape,flush=True)

# The released scores are the reproducible baseline. Recover test predictions
# with the same outer fit and chosen C, since adds_anything only returns OOF.
def test_scores(a,b,stack):
    train_z,test_z = bank._standardise(np.column_stack([O,a.astype("f")]),
                                      np.column_stack([T,b.astype("f")]))
    result = np.zeros(len(b))
    for k,c in enumerate(stack["C"]):
        fit = folds!=k
        w = bank.fit_lr(train_z[fit],y[fit],c)
        np.testing.assert_allclose(bank._predict(w,train_z[~fit]),stack["oof"][~fit],atol=1e-4)
        result += bank._predict(w,test_z)/5
    return result

for name,(a,b) in [("trees",tree),("random",random_net)]:
    print("Testing",name,flush=True)
    r = bank.adds_anything(a,O=O,y=y,folds=folds,base=base)
    stack = r.pop("stack")
    print(r["text"],flush=True)
    r["C"] = stack["C"]
    r["fold_gains"] = (stack["fold_aucs"]-base["fold_aucs"]).tolist()
    # Replace only the 50% bank component, retaining the existing tree correction.
    candidate = z+.5*(stack["oof"]-base_oof)
    delta = bank.fold_aucs(y,candidate,folds)-bank.fold_aucs(y,z,folds)
    r["candidate_auc"] = bank.auc(y,candidate)
    r["candidate_gains"] = delta.tolist()
    report[name] = r
    print(r,flush=True)
    (out/"nested-additions.json").write_text(json.dumps(report,indent=2))
    if np.all(delta>0) and r["candidate_auc"]>bank.auc(y,z):
        test = ref["test"]+.5*(test_scores(a,b,stack)-base_test)
        assert np.isfinite(test).all()
        bank.write_submission(test,ids=sample.id,path=out/f"nested-{name}.csv")

"""Refit the 393-member stack with a GIRAFFE swap or next2060 additions."""
import argparse
import importlib.util
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from giraffe_update import load, new, old
from rank_screen import folds, out, sample, y, z, test

parser = argparse.ArgumentParser()
parser.add_argument("--v6",action="store_true")
parser.add_argument("--next22",action="store_true")
args = parser.parse_args()
if args.next22:
    stem = "next22-v6" if args.v6 else "next22-nested"
else:
    stem = "replace-giraffe6" if args.v6 else "replace-giraffe"
root = Path("data/full-bank")
def verify(path,digest):
    assert sha256(path.read_bytes()).hexdigest()==digest,path


verify(root/"members.csv","a2849534067a91ac2d02d580b08e4a0e964ef62030afff151a214ac6b89bf20f")
verify(root/"load_bank.py","ebd0f6ceb3d49533e4ef9969e7296f86c767dfa370ff0a96424c938843fe816d")
spec = importlib.util.spec_from_file_location("bank",root/"load_bank.py")
bank = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bank)
np.testing.assert_array_equal(bank.shared_folds(),folds)
names,O,T,info = bank.load_bank()
assert len(set(names))==len(names)==393
for row in info.itertuples():
    for part in ("oof","test"):
        verify(root/part/(row.name+".npy"),getattr(row,"sha256_"+part))
i = names.index("superduperspacezebra_"+old)
a,b = load(old)
np.testing.assert_array_equal(O[:,i],a)
np.testing.assert_array_equal(T[:,i],b)
if args.next22:
    from next_bank import load_next
    from rank_screen import normal
    train_new,test_new = load_next()
    # Rank normalization is label-free. Preserve the original 393 bank columns.
    O = np.column_stack([O]+[normal(train_new[c]).astype("f") for c in train_new])
    T = np.column_stack([T]+[normal(test_new[c]).astype("f") for c in test_new])
if args.v6:
    from giraffe_v6 import verified_v6
    O[:,i],T[:,i] = verified_v6()
elif not args.next22:
    O[:,i],T[:,i] = load(new)
verify(root/"stack/stack_oof_logit.npy","b7ed3028059cf7f5c9f596388dec2780dab661e16a2512c9a504abab32a3b089")
verify(root/"stack/stack_test_logit.npy","10110998581e5a73cf93c00f5626e47323406fb5f28d429f28dcf133e4931ab4")
base = np.load(root/"stack/stack_oof_logit.npy").astype(float)
previous = np.load(root/"stack/stack_test_logit.npy").astype(float)
print("Verified",stem,O.shape,flush=True)
r = bank.nested_stack(O,y,T,folds=folds,verbose=True)
score = z+.5*(r["oof"]-base)
pred = test+.5*(r["test"]-previous)
assert np.isfinite(pred).all()
gains = bank.fold_aucs(y,score,folds)-bank.fold_aucs(y,z,folds)
report = dict(stack_auc=r["auc"],previous_stack_auc=roc_auc_score(y,base),
              C=r["C"],auc=roc_auc_score(y,score),gains=gains.tolist())
print(report)
(out/f"{stem}.json").write_text(json.dumps(report,indent=2))
if min(gains)>0 and report["auc"]>roc_auc_score(y,z):
    sample.assign(attrition=expit(pred)).to_csv(out/f"{stem}.csv",index=False)

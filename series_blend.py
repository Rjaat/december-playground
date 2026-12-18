"""Compare goodpjw2008's Part 4 nested stack with the cross_bank.py blend."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

root = Path("data/series")
test_path = root / "part4_submission_stack_p4.csv"
assert hashlib.sha256(test_path.read_bytes()).hexdigest() == (
    "8e116baa232b985f9f219f8b2d82e5ce663006fb7854a0f80eafd783b4c6cc7f")
oof = pd.read_csv(root / "part4_stack_p4_oof.csv")
test = pd.read_csv(test_path)
train = pd.read_csv("data/train.csv", usecols=["id", "attrition"])
sample = pd.read_csv("data/sample_submission.csv")
prior = np.load("outputs/cross-bank.npz")
for ids, given, cached in [(train.id, oof.id, prior["ids"]),
                            (sample.id, test.id, prior["test_ids"])]:
    assert ids.is_unique
    np.testing.assert_array_equal(ids, given)
    np.testing.assert_array_equal(ids, cached)

y = train.attrition.eq("Yes").to_numpy()
for seed, labels in [(7, oof.fold), (42, oof.fold_s42)]:
    splitter = StratifiedKFold(5, shuffle=True, random_state=seed)
    for k, (_, v) in enumerate(splitter.split(y, y)):
        np.testing.assert_array_equal(np.flatnonzero(labels == k), v)

z = logit(oof.oof.to_numpy())
zt = logit(test.attrition.to_numpy())
assert np.isfinite(z).all() and np.isfinite(zt).all()
for w in (0, 2/3, 1):
    score = (1-w)*prior["score"] + w*z
    aucs = [roc_auc_score(y[v], score[v]) for v in
            (oof.fold_s42.to_numpy() == k for k in range(5))]
    print(w, roc_auc_score(y, score), aucs)
    if w == 0:
        baseline = np.array(aucs)
    elif w == 2/3 and np.all(aucs > baseline):
        sample["attrition"] = expit((1-w)*prior["test_score"] + w*zt)
        assert sample.attrition.between(0, 1).all()
        sample.to_csv("outputs/series-blend.csv", index=False)

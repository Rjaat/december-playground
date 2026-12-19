"""Reproduce the Dec 18 equal logit blend, conditional on beating the incumbent."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata

# Pin the Dec 17 download. The source arrays use CSV row order without IDs.
for file, digest in {
    "super-bank/folds_skf5_seed42.npy": "3d5bf2b84f4b394b0682dfcbff30221a25cf6757a620e84e1587f8b39620990b",
    "super-bank/stack/stack_oof_logit.npy": "b7ed3028059cf7f5c9f596388dec2780dab661e16a2512c9a504abab32a3b089",
    "super-bank/stack/stack_test_logit.npy": "10110998581e5a73cf93c00f5626e47323406fb5f28d429f28dcf133e4931ab4",
    "series/part4_submission_stack_p4.csv": "8e116baa232b985f9f219f8b2d82e5ce663006fb7854a0f80eafd783b4c6cc7f",
}.items():
    assert hashlib.sha256((Path("data") / file).read_bytes()).hexdigest() == digest

import super_blend as s

np.testing.assert_array_equal(s.train.id, np.arange(699689))
np.testing.assert_array_equal(s.sample.id, np.arange(699689, 999556))
np.testing.assert_array_equal(s.sample.id, pd.read_csv("data/test.csv", usecols=["id"]).id)
assert set(s.train.attrition.unique()) == {"Yes", "No"}
auc, folds = s.report((s.base + s.sb_oof)/2, "equal blend")
assert np.all(folds > s.base_folds) and round(auc, 6) == 0.837867
score = (s.base_test + s.sb_test)/2
shift = np.abs(rankdata(score) - rankdata(s.base_test))
print("Absolute test rank change (median, p90)", np.percentile(shift, [50, 90]))
out = s.sample.copy()
out["attrition"] = expit(score)
assert out.attrition.between(0, 1).all() and len(out) == 299867
out.to_csv("outputs/half-super.csv", index=False)

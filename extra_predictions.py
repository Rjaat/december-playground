"""Screen additional OOF predictions for signal beyond the equal blend."""
from hashlib import sha256
from pathlib import Path
import json
import runpy
import numpy as np
import pandas as pd
from scipy.special import logit
from residual_check import check, results, s, z, zt

state = runpy.run_path("compare_xgb_v2.py")
for k, v in enumerate(s.folds):
    for parent in ["improve", "gpu-v2/outputs/improve"]:
        cache = np.load(f"outputs/{parent}/cat-fold{k}.npz")
        np.testing.assert_array_equal(cache["indices"], v)
local = logit(state["oofs"][.25])
test = logit(np.mean(state["tests"][.25], axis=0))
check("local-disagreement", (local-z)[:,None], (test-zt)[:,None])

root = Path("data/public-bank")
def read(part, digest, ids):
    path = root / f"lab_{part}.parquet"
    assert sha256(path.read_bytes()).hexdigest() == digest
    df = pd.read_parquet(path)
    np.testing.assert_array_equal(df.pop("id"), ids)
    assert np.isfinite(df.values).all()
    return df

a = read("oof", "f827258bb7a1ef8eee5d025cb20ed36b9e0c122ed6335ba517ad0490133a7be0", s.train.id)
b = read("test", "18fbd1a647be47b4aebb0ef9a1b80fa361f528c599b4b61dc771f5edc3226ea2", s.sample.id)
np.testing.assert_array_equal(a.pop("fold"), s.folds_ref)
assert a.columns.equals(b.columns)
for name, cols in [
    ("lab-transformers", a.filter(like="gen_tf_").columns),
    ("lab-original", ["xgb_d2_knn_to_original"]),
    ("lab-all", a.columns),
]:
    check(name, a[cols].values-z[:,None], b[cols].values-zt[:,None])
Path("outputs/extra-check.json").write_text(json.dumps(results, indent=2))

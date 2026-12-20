"""Test the released CC0 GIRAFFE nine-family update against submission 60124142."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from rank_screen import folds, out, train, sample, y
from evaluate_generative import screen
from evaluate_hybrid import contrast

root = Path("data/giraffe20")
new = "giraffe_v5_pure_9fam"
old = "giraffe_v4_pure_nested"
manifest = json.loads((root/"manifest_v5.json").read_text())[new]
assert sha256((root/"id_fold_map.csv").read_bytes()).hexdigest() == "f9fa42b4d97ad0e2462d59e4b5c0bacca7db99b71b23503949005ad1f44c3a5a"
mapping = pd.read_csv(root/"id_fold_map.csv")
np.testing.assert_array_equal(mapping.id,train.id)
np.testing.assert_array_equal(mapping.fold5,folds)
np.testing.assert_array_equal(sample.id,pd.read_csv("data/test.csv",usecols=["id"]).id)
digests = {
    new: ["aca53cd4546a11e35044dcba534467b8d01781018c1cde59d04dafec71a68b78",
          "1e7210ec44c392c3fe5a0a2fd7bbc767f1e252a96a7c71d1ebbffaad0d87e954"],
    old: ["4c65f25657f65c9983941a3c94ed781fe502f6d237468210e646c5e3a6e8d335",
          "3ae3981b669ff92f9e5ae7f51445b89756f71fbc8a77108f48ee89e7190a1b9f"]}


def load(name):
    values = []
    for split, length, digest in zip(["oof","test"],[len(train),len(sample)],digests[name]):
        path = root/f"{name}_{split}.npy"
        assert sha256(path.read_bytes()).hexdigest() == digest
        if name == new:
            assert digest.startswith(manifest[f"{split}_sha256_16"])
        data = np.load(path).astype(float)
        assert data.shape==(length,) and np.isfinite(data).all()
        values.append(data)
    return values


if __name__ == "__main__":
    a,b = load(new)
    c,d = load(old)
    measured = [roc_auc_score(y[v],a[v]) for v in (folds==k for k in range(5))]
    np.testing.assert_allclose(measured,manifest["fold5_aucs"],rtol=0,atol=1e-6)
    assert round(roc_auc_score(y,a),6)==manifest["oof_auc"]
    report = dict(direct=screen("giraffe5",a,b),
                  update=contrast(a,b,c,d,"giraffe5-update"),
                  previous=roc_auc_score(y,c))
    print(report)
    (out/"giraffe5.json").write_text(json.dumps(report,indent=2))

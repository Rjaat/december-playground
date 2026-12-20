"""Verify and compare Sofiya Maslennikova's CC0 GIRAFFE v6 and v5 releases."""
import json
from pathlib import Path
from hashlib import sha256
import numpy as np
from sklearn.metrics import roc_auc_score
from evaluate_generative import screen
from evaluate_hybrid import contrast
from giraffe_update import load,new,root
from rank_screen import folds, y, out, sample

folder = Path("data/giraffe21")
name = "giraffe_v6_pure_moe"
manifest = json.loads((folder/"manifest_v6.json").read_text())[name]
assert (folder/"id_fold_map.csv").read_bytes()==(root/"id_fold_map.csv").read_bytes()


def read(part,length,digest):
    path = folder/f"{name}_{part}.npy"
    assert sha256(path.read_bytes()).hexdigest()==digest
    assert digest.startswith(manifest[part+"_sha256_16"])
    score = np.load(path).astype(float)
    assert score.shape==(length,) and np.isfinite(score).all()
    return score


def verified_v6():
    a = read("oof",len(y),"0fdf5e817351a5134793b747b939c0e5debafce40cfed81a91b21b93a0e19886")
    b = read("test",len(sample),"eee02ad63aaaa7fcd8fd7c805f04af1e15b175ca96357d014ac3fc178bb73467")
    measured = [roc_auc_score(y[v],a[v]) for v in (folds==i for i in range(5))]
    np.testing.assert_allclose(measured,manifest["fold5_aucs"],rtol=0,atol=1e-6)
    assert round(roc_auc_score(y,a),6)==manifest["oof_auc"]
    return a,b


if __name__=="__main__":
    a,b = verified_v6()
    c,d = load(new)
    report = dict(direct=screen("giraffe6",a,b),
                  update=contrast(a,b,c,d,"giraffe6-update"),
                  previous=roc_auc_score(y,c))
    print(report)
    (out/"giraffe6.json").write_text(json.dumps(report,indent=2))

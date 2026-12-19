"""Cross-fit regularized corrections with the existing public blend as offset."""
import json
from pathlib import Path
import numpy as np
from scipy.special import expit, logit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import half_super as incumbent

s = incumbent.s
z = (s.base + s.sb_oof)/2
zt = incumbent.score
y = s.y.astype(float)
hr = np.load("outputs/hr_pairs.npz")
np.testing.assert_array_equal(hr["ids"], np.r_[s.train.id, s.sample.id])
features = np.column_stack([hr[c] for c in hr.files if c != "ids"])
baseline = incumbent.folds
results = {}


def check(name, x, test):
    # Single regularized Newton step about the fixed incumbent score.
    oof = z.copy()
    pred = zt.copy()
    for k, v in enumerate(s.folds):
        fit = s.folds_ref != k
        scaler = StandardScaler().fit(x[fit])
        a = scaler.transform(x[fit]).astype(float)
        p = expit(z[fit])
        h = a.T @ (a * (p*(1-p))[:, None])
        coef = np.linalg.solve(h + 10000*np.eye(a.shape[1]), a.T @ (y[fit]-p))
        oof[v] += scaler.transform(x[v]) @ coef
        pred += (scaler.transform(test) @ coef)/len(s.folds)
    pooled, scores = s.report(oof, name)
    delta = scores - baseline
    print("fold gains", delta, flush=True)
    results[name] = dict(auc=pooled, delta=delta.tolist())
    if name != "shuffled-hr" and np.all(delta > 0) and pooled > incumbent.auc:
        out = s.sample.copy()
        out["attrition"] = expit(pred)
        assert out.attrition.between(0, 1).all()
        out.to_csv(f"outputs/{name}.csv", index=False)
        if name == "local-disagreement":
            np.savez("outputs/incumbent.npz", ids=s.train.id, test_ids=s.sample.id,
                     y=y, folds=s.folds_ref, z=oof, test=pred)


check("hr-pairs", features[:len(y)], features[len(y):])
# Negative control, permuted independently of labels.
rng = np.random.default_rng(42)
check("shuffled-hr", rng.permutation(features[:len(y)]), features[len(y):])
Path("outputs/residual-check.json").write_text(json.dumps(results, indent=2))

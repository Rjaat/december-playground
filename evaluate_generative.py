"""Screen GPU likelihood ratios against the exact 60124142 incumbent."""
import json
import numpy as np
from sklearn.metrics import roc_auc_score
from rank_screen import evaluate, folds, normal, out, ref, results, y, z


def contributions(labels, scores):
    """Per-class AUC contributions, counting tied pairs as half wins."""
    positive = scores[labels == 1]
    negative = scores[labels == 0]

    def fraction_below(a,b):
        b = np.sort(b)
        return (b.searchsorted(a,"left")+b.searchsorted(a,"right"))/(2*len(b))

    return fraction_below(positive,negative), fraction_below(-negative,-positive)


def validate(model):
    for key in ("ids","test_ids","folds"):
        np.testing.assert_array_equal(model[key], ref[key])
    np.testing.assert_array_equal(model["labels"], y)
    a,b = model["oof"],model["test"]
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert a.shape == z.shape and b.shape == ref["test"].shape
    return a,b


def screen(name, a, b):
    evaluate(name,a,b)
    report = results[name]
    candidate = z.copy()
    for k,w in enumerate(report["weights"]):
        v = folds == k
        candidate[v] += w*(normal(a[v])-normal(z[v]))
    before = contributions(y,z)
    after = contributions(y,candidate)
    np.testing.assert_allclose([c.mean() for c in after],report["auc"])
    report["gain"] = report["auc"] - roc_auc_score(y,z)
    report["paired_se_fixed_predictions"] = float(np.sqrt(sum(
        (new-old).var(ddof=1)/len(old) for old,new in zip(before,after))))
    report["eligible"] = bool(min(report["gains"])>0 and report["gain"]>0)
    return report


def main():
    report = screen("generative", *validate(np.load(out/"generative/generative.npz")))
    print(json.dumps(report,indent=2))
    (out/"generative-report.json").write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()

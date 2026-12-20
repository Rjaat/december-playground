"""Evaluate only the predefined mean of both random-order seeds for submission."""
import json
import numpy as np
from sklearn.metrics import roc_auc_score
from evaluate_generative import validate, screen, out, y


def combine(models):
    assert set(models) == {73,137}
    estimates = []
    for seed, model in models.items():
        assert model["seed"].item() == seed
        estimates.append(validate(model))
    return tuple(np.mean(parts,axis=0) for parts in zip(*estimates))


if __name__ == "__main__":
    models = {i:np.load(out/f"random/seed-{i}.npz") for i in (73,137)}
    a,b = combine(models)
    report = screen("random-fields",a,b)
    report["individual_auc"] = {i:roc_auc_score(y,m["oof"]) for i,m in models.items()}
    report["seed_correlation"] = np.corrcoef(models[73]["oof"],models[137]["oof"])[0,1]
    print(json.dumps(report,indent=2))
    (out/"random-report.json").write_text(json.dumps(report,indent=2))

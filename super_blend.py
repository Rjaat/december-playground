"""Compare the current-best blend (2/3 Part4 + 1/3 cross-bank) with adding
dariushafshar's 393-model super-bank nested stack (same seed-42 folds).

The super-bank already contains the Tsiakoulias, Mamarin and goodpjw2008
members (see data/super-bank/banks.csv), so the interesting questions are:
  1. how does the author's nested stack score here (README claims 0.837836)?
  2. does our older blend add anything on top of it (logit-level weights)?
Adoption rule matches the repo: all five folds must improve, coarse weights,
no public-score fitting. Selection bias caveat applies to any weight choice.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

root = Path("data/super-bank")
train = pd.read_csv("data/train.csv", usecols=["id", "attrition"])
sample = pd.read_csv("data/sample_submission.csv")
y = train.attrition.eq("Yes").to_numpy()

# --- super-bank verification (folds, shapes, finiteness) ---
folds_sb = np.load(root / "folds_skf5_seed42.npy")
splitter = StratifiedKFold(5, shuffle=True, random_state=42)
folds_ref = np.empty(len(y), dtype=np.int8)
for k, (_, v) in enumerate(splitter.split(y, y)):
    folds_ref[v] = k
np.testing.assert_array_equal(folds_sb, folds_ref)
sb_oof = np.load(root / "stack" / "stack_oof_logit.npy").astype(np.float64)
sb_test = np.load(root / "stack" / "stack_test_logit.npy").astype(np.float64)
assert len(sb_oof) == len(y) and len(sb_test) == len(sample)
assert np.isfinite(sb_oof).all() and np.isfinite(sb_test).all()

# --- current-best baseline, recomputed exactly as series_blend.py does ---
prior = np.load("outputs/cross-bank.npz")
part4_oof = pd.read_csv("data/series/part4_stack_p4_oof.csv")
part4_test = pd.read_csv("data/series/part4_submission_stack_p4.csv")
np.testing.assert_array_equal(train.id, part4_oof.id)
np.testing.assert_array_equal(sample.id, part4_test.id)
np.testing.assert_array_equal(train.id, prior["ids"])
np.testing.assert_array_equal(sample.id, prior["test_ids"])
fold_of = part4_oof.fold_s42.to_numpy()
np.testing.assert_array_equal(fold_of, folds_ref)
z_part4 = logit(part4_oof.oof.to_numpy())
zt_part4 = logit(part4_test.attrition.to_numpy())
W_PART4 = 2 / 3
base = (1 - W_PART4) * prior["score"] + W_PART4 * z_part4
base_test = (1 - W_PART4) * prior["test_score"] + W_PART4 * zt_part4

folds = [np.flatnonzero(fold_of == k) for k in range(5)]


def report(score, name):
    aucs = np.array([roc_auc_score(y[v], score[v]) for v in folds])
    pooled = roc_auc_score(y, score)
    print(f"{name}: pooled {pooled:.6f} | folds "
          + " ".join(f"{a:.6f}" for a in aucs), flush=True)
    return pooled, aucs


base_pooled, base_folds = report(base, "baseline 2/3 Part4 + 1/3 cross-bank")
sb_pooled, sb_folds = report(sb_oof, "super-bank 393-model stack alone")

report_out = {}
candidate = None
for w in (0.1, 0.2, 0.25, 1 / 3, 0.5):
    score = (1 - w) * base + w * sb_oof
    pooled, aucs = report(score, f"baseline + {w:.3f} super-bank")
    report_out[f"w={w:.3f}"] = dict(auc=pooled, folds=aucs.tolist(),
                                    beats_both=bool(np.all(aucs > sb_folds)
                                                    and np.all(aucs > base_folds)))
    if candidate is None and np.all(aucs > sb_folds) and np.all(aucs > base_folds):
        candidate = w

print()
if candidate is not None:
    w = candidate
    out = sample.copy()
    out["attrition"] = expit((1 - w) * base_test + w * sb_test)
    assert out.attrition.between(0, 1).all()
    out.to_csv("outputs/super-blend.csv", index=False)
    np.savez("outputs/super-blend.npz", ids=train.id,
             score=(1 - w) * base + w * sb_oof,
             test_ids=sample.id, test_score=(1 - w) * base_test + w * sb_test)
    print(f"CANDIDATE: baseline + {w:.3f} super-bank -> outputs/super-blend.csv")
else:
    print("No baseline+super-bank weight beat the stack alone on all folds.")
    print("Super-bank stack alone is the candidate if it also beats the baseline.")
    if sb_pooled > base_pooled:
        out = sample.copy()
        out["attrition"] = expit(sb_test)
        assert out.attrition.between(0, 1).all()
        out.to_csv("outputs/super-only.csv", index=False)
        print("Wrote outputs/super-only.csv (stack alone, expit of its test logit).")

Path("outputs/super-blend.json").write_text(json.dumps(report_out, indent=2))

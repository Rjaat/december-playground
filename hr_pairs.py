"""Measure source-data support for individual field values and pairs."""
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

src = Path("data/original/employee_attrition_hr_2026.csv")
assert sha256(src.read_bytes()).hexdigest() == "46f96a32f09160995ab8e48e990f0d4716b9a00591d8092d1eff42fa2cf7b293"
original = pd.read_csv(src).drop(columns="employee_id")
labels = original.pop("attrition")
assert labels.value_counts().to_dict() == {"Yes": 895, "No": 4105}
y = labels.eq("Yes").to_numpy(dtype=float)
rows = pd.concat([pd.read_csv(f"data/{part}.csv") for part in ("train", "test")],
                 ignore_index=True)
ids = rows.pop("id")
rows.pop("attrition")
np.testing.assert_array_equal(ids, np.arange(999556))
assert set(original) == set(rows)
assert rows.merge(original, how="inner").empty
frame = pd.concat([original, rows], ignore_index=True)
assert not frame.isna().any().any()
codes = {col: pd.factorize(frame[col])[0].astype(np.int32) for col in original}
width = {col: int(x.max())+1 for col, x in codes.items()}
del rows, frame
features = {}


def accumulate(key, group):
    n = len(y)
    count = np.bincount(key[:n], minlength=int(key.max())+1)
    pos = np.bincount(key[:n], weights=y, minlength=len(count))
    for name, stat in [
        ("support", np.log1p(count)),
        ("missing", count == 0),
        ("vote", (pos - count*y.mean())/(count+5)),
    ]:
        dest = features.setdefault(group+"_"+name, np.zeros(len(ids), dtype=np.float32))
        dest += stat[key[n:]]


for c, x in codes.items():
    accumulate(x, "single")
for a, b in combinations(codes, 2):
    group = "income" if "monthly_income" in (a,b) else f"pair{int(width[a]>=25)+int(width[b]>=25)}"
    accumulate(codes[a]*width[b]+codes[b], group)
np.savez("outputs/hr_pairs.npz", ids=ids, **features)
print(len(features), "source features, no exact row overlaps")

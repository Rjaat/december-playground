"""Check which Mamarin lab predictions the 393-member bank already contains."""
import json
import numpy as np
import pandas as pd
from rank_screen import train, sample, folds, out
from pathlib import Path
from hashlib import sha256

bank = Path("data/full-bank")
lab = Path("data/public-bank")
members = pd.read_csv(bank/"members.csv").set_index("name")
def load(file,digest,ids):
    path = lab/file
    assert sha256(path.read_bytes()).hexdigest()==digest
    df = pd.read_parquet(path)
    np.testing.assert_array_equal(df.pop("id"),ids)
    if "fold" in df:
        np.testing.assert_array_equal(df.pop("fold"),folds)
    return df

a = load("lab_oof.parquet","f827258bb7a1ef8eee5d025cb20ed36b9e0c122ed6335ba517ad0490133a7be0",train.id)
b = load("lab_test.parquet","18fbd1a647be47b4aebb0ef9a1b80fa361f528c599b4b61dc771f5edc3226ea2",sample.id)
negative = load("controls_oof.parquet","05f17b197539ccbd0381c80803172ed6c438c105f9299dfc035c2a588af618f7",train.id)
assert a.columns.equals(b.columns)
assert all(c.startswith("shuffled__") for c in negative)
records = {}
for c in a:
    row = members.loc["georgymamarin_"+c.replace("__","_")]
    name = row.name if row.in_stack else row.dup_of
    assert members.loc[name,"in_stack"]
    r = {}
    for split,values in [("oof",a[c]),("test",b[c])]:
        col = np.load(bank/split/(name+".npy"))
        r[split] = float(np.corrcoef(values,col)[0,1])
    records[c] = dict(member=name, included=bool(row.in_stack),correlation=r)
print("Included",sum(item["included"] for item in records.values()),"of",len(records))
print("Shuffled controls",len(negative.columns))
print("Lowest correlations",sorted((min(v["correlation"].values()),k) for k,v in records.items())[:4])
(out/"lab-overlap.json").write_text(json.dumps(records,indent=2))

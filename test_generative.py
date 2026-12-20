"""Validate full vocabulary, class likelihood sign and causal masking on CPU."""
import sys
sys.path.insert(0,"kaggle-generative")
from generative import Generator, encode, predict, nll, torch, pd
torch.set_num_threads(3)
torch.backends.mkldnn.enabled = False
frame = pd.concat([pd.read_csv(f"data/{p}.csv").drop(columns=["id","attrition"],errors="ignore")
                   for p in ("train","test")],ignore_index=True)
x,sizes = encode(frame)
assert x.shape == (999556,28)
model = Generator(sizes).eval()
with torch.no_grad():
    rows = x[:16]
    y = torch.zeros(len(rows),dtype=torch.long)
    changed = rows.clone()
    changed[:,10:] = x[64:80,10:]
    torch.testing.assert_close(model(rows,y)[:,:11],model(changed,y)[:,:11])
    expected = nll(model,rows,y).sum(1)-nll(model,rows,y+1).sum(1)
    torch.testing.assert_close(predict(model,rows),expected,atol=5e-5,rtol=1e-4)
    print("passed", x.shape, max(sizes))

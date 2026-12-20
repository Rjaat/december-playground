"""Check field alignment, causality and likelihood direction under permutations."""
import sys
sys.path.insert(0,"kaggle-random")
from random_fields import Generator, encode, predict, nll, torch, pd
torch.set_num_threads(3)
torch.backends.mkldnn.enabled = False
torch.manual_seed(17)
frame = pd.concat([pd.read_csv(f"data/{p}.csv").drop(columns=["id","attrition"],errors="ignore")
                   for p in ("train","test")],ignore_index=True)
x,sizes = encode(frame)
assert x.shape == (999556,28)
model = Generator(sizes).eval()
rows = x[:16]
y = torch.zeros(len(rows),dtype=torch.long)
with torch.no_grad():
    for order in [torch.arange(28),torch.arange(27,-1,-1),torch.randperm(28)]:
        changed = rows.clone()
        changed[:,order[10:]] = x[64:80,order[10:]]
        before = model(rows,y,order)
        after = model(changed,y,order)
        torch.testing.assert_close(before[:,order[:11]],after[:,order[:11]])
        assert (before[:,model.invalid] == -10000).all()
        expected = nll(model,rows,y,order).sum(1)-nll(model,rows,y+1,order).sum(1)
        torch.testing.assert_close(predict(model,rows,order),expected,atol=5e-5,rtol=1e-4)
print("All three field orders passed")

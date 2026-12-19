"""Five-fold neural interaction model. No external predictions or target encodings."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

hosted = Path("/kaggle/input").is_dir()
root = (next(Path("/kaggle/input").rglob("playground-series-s6e12/train.csv")).parent
        if hosted else Path("data"))
output = Path("/kaggle/working") if hosted else Path("outputs/nn-local")
output.mkdir(exist_ok=True, parents=True)
device = "cuda" if hosted else "cpu"
if not hosted:
    torch.backends.mkldnn.enabled = False
    torch.set_num_threads(4)
train = pd.read_csv(root/"train.csv")
test = pd.read_csv(root/"test.csv")
y = train.pop("attrition").eq("Yes").to_numpy(dtype="float32")
frame = pd.concat([train, test], ignore_index=True).drop(columns="id")
assert not frame.isna().any().any()
# Unsupervised vocabulary shared across rows. Distinct IDs for each column.
tokens, numeric, size = [], [], 0
for c in frame:
    v = frame[c]
    code, levels = pd.factorize(v, sort=True)
    tokens.append(code + size)
    size += len(levels)
    if pd.api.types.is_numeric_dtype(v) and len(levels) > 4:
        a = v.to_numpy(dtype="float32")
        numeric.append(np.clip((a-a.mean())/a.std(), -4, 4))
        if len(levels) > 20:
            tokens.append(size + code*16//len(levels))
            size += 16
x = torch.tensor(np.stack(tokens, axis=1), device=device, dtype=torch.long)
u = torch.tensor(np.stack(numeric, axis=1), device=device, dtype=torch.float32)
target = torch.tensor(y, device=device)


class Interactions(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(size, 8)
        nn.init.normal_(self.emb.weight, std=.08)
        self.dropout = nn.Dropout(.15)
        self.net = nn.Sequential(
            nn.Linear(x.size(1)*8 + u.size(1) + 8, 192), nn.BatchNorm1d(192),
            nn.SiLU(), nn.Dropout(.3), nn.Linear(192, 64), nn.SiLU(),
            nn.Dropout(.15), nn.Linear(64, 1))

    def forward(self, idx):
        e = self.dropout(self.emb(x[idx]))
        # Sum pairwise products without materializing every pair.
        pairs = .5*(e.sum(1).square() - e.square().sum(1))
        return self.net(torch.cat([e.flatten(1), u[idx], pairs], 1)).flatten()


torch.manual_seed(2026)
oof = np.empty(len(y))
test_idx = torch.arange(len(y), len(frame), device=device)
pred = np.zeros(len(test))
for fold, (fit, val) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
    model = Interactions().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10, eta_min=.0003)
    tr = torch.tensor(fit, device=device)
    ev = torch.cat([torch.tensor(val, device=device), test_idx])
    snapshots = []
    for epoch in range(10):
        model.train()
        for idx in tr[torch.randperm(len(tr), device=device)].split(4096):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(model(idx), target[idx])
            loss.backward()
            opt.step()
        schedule.step()
        if epoch in (4, 6, 8, 9):
            model.eval()
            with torch.no_grad():
                snapshots.append(torch.cat([model(i) for i in ev.split(8192)]).cpu().numpy())
    z = np.mean(snapshots, axis=0)
    assert np.isfinite(z).all()
    oof[val] = z[:len(val)]
    pred += z[len(val):]/5
    print(fold, roc_auc_score(y[val], oof[val]), flush=True)
print("Pooled", roc_auc_score(y, oof))
np.savez(output/"interactions.npz", ids=train.id.to_numpy(), test_ids=test.id.to_numpy(),
         oof=oof, test=pred, labels=y)

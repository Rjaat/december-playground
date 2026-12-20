"""Label-conditioned autoregressive field transformer for S6E12."""
import math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

HOSTED = Path("/kaggle/input").is_dir()
DEVICE = "cuda" if HOSTED else "cpu"
WIDTH = 96
VOCAB = 352


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3*WIDTH)
        self.proj = nn.Linear(WIDTH, WIDTH)
        self.ff = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 2*WIDTH),
                                nn.GELU(), nn.Linear(2*WIDTH, WIDTH))

    def forward(self, x):
        b, length, _ = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b,length,3,3,32).permute(2,0,3,1,4)
        h = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x = x + self.proj(h.transpose(1,2).reshape(b,length,WIDTH))
        return x + self.ff(x)


class Generator(nn.Module):
    def __init__(self, sizes):
        super().__init__()
        n = len(sizes)
        self.value = nn.Embedding(n*VOCAB, WIDTH)
        self.field = nn.Embedding(n, WIDTH)
        self.label = nn.Embedding(2, WIDTH)
        self.body = nn.Sequential(Block(), Block(), Block(), nn.LayerNorm(WIDTH))
        self.head = nn.Parameter(torch.randn(n, WIDTH, VOCAB)/math.sqrt(WIDTH))
        self.register_buffer("pos", torch.arange(n))
        self.register_buffer("invalid", torch.arange(VOCAB)[None,:] >= torch.tensor(sizes)[:,None])

    def forward(self, x, label):
        # Token j sees the previous value, current field identity and hypothesized class.
        prev = self.value(x[:,:-1] + VOCAB*self.pos[:-1])
        h = F.pad(prev, (0,0,1,0)) + self.field(self.pos) + .35*self.label(label)[:,None,:]
        scores = torch.bmm(self.body(h).transpose(0,1), self.head).transpose(0,1)
        return scores.masked_fill(self.invalid, -1e4)


def encode(frame):
    income = frame.pop("monthly_income")
    frame["income_hundreds"] = income//100
    frame["income_units"] = income%100
    assert not frame.isna().any().any()
    cols = [pd.factorize(frame[c], sort=True)[0] for c in frame]
    sizes = [int(c.max())+1 for c in cols]
    assert max(sizes) <= VOCAB
    return torch.tensor(np.stack(cols,axis=1),dtype=torch.long,device=DEVICE), sizes


def nll(net, rows, classes):
    logits = net(rows, classes)
    return F.cross_entropy(logits.reshape(-1,VOCAB), rows.flatten(),
                           reduction="none").view_as(rows)


@torch.no_grad()
def predict(net, rows):
    net.eval()
    # log P(x | attrition) - log P(x | retention)
    cls = torch.arange(2, device=rows.device).repeat_interleave(len(rows))
    neg, pos = nll(net, rows.repeat(2,1), cls).float().sum(1).chunk(2)
    return neg-pos


def main():
    root = next(Path("/kaggle/input").rglob("playground-series-s6e12/train.csv")).parent if HOSTED else Path("data")
    out = Path("/kaggle/working") if HOSTED else Path("outputs/generative-smoke")
    out.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(42)
    if not HOSTED:
        torch.set_num_threads(3)
        torch.backends.mkldnn.enabled = False
    train = pd.read_csv(root/"train.csv",nrows=None if HOSTED else 2000)
    test = pd.read_csv(root/"test.csv",nrows=None if HOSTED else 100)
    y = train.pop("attrition").eq("Yes").to_numpy(dtype=np.int64)
    x,sizes = encode(pd.concat([train,test],ignore_index=True).drop(columns="id"))
    labels = torch.tensor(y, device=DEVICE)
    oof = np.full(len(y),np.nan)
    pred = np.zeros(len(test))
    folds = np.full(len(y),-1)
    epochs = 12 if HOSTED else 1
    batch = 1024 if HOSTED else 128
    for k,(fit,valid) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(y,y)):
        model = Generator(sizes).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.02)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer,.002,epochs=epochs,
            steps_per_epoch=math.ceil(len(fit)/batch),pct_start=.15)
        scaler = torch.amp.GradScaler("cuda",enabled=HOSTED)
        idx = torch.tensor(fit,device=DEVICE)
        for epoch in range(epochs):
            model.train()
            for i in idx[torch.randperm(len(idx),device=DEVICE)].split(batch):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=DEVICE,enabled=HOSTED):
                    loss = nll(model,x[i],labels[i]).mean()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                scaler.step(optimizer)
                scaler.update()
                schedule.step()
            print(k,epoch,loss.item(),flush=True)
        ev = torch.tensor(np.r_[valid,np.arange(len(train),len(x))],device=DEVICE)
        with torch.autocast(device_type=DEVICE,enabled=HOSTED):
            scores = torch.cat([predict(model,x[i]) for i in ev.split(batch//2)]).cpu().numpy()
        assert np.isfinite(scores).all()
        oof[valid] = scores[:len(valid)]
        pred += scores[len(valid):]/5
        folds[valid] = k
        print("fold",k,roc_auc_score(y[valid],oof[valid]),flush=True)
    print("pooled",roc_auc_score(y,oof),flush=True)
    np.savez(out/"generative.npz",ids=train.id.to_numpy(),test_ids=test.id.to_numpy(),
             labels=y,folds=folds,oof=oof,test=pred)


if __name__ == "__main__":
    main()

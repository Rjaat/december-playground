"""Hybrid likelihood and classification training on randomized fields."""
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
WIDTH = 128
SEEDS = (73, 137)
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
        q, k, v = self.qkv(self.norm(x)).view(b,length,3,WIDTH//32,32).permute(2,0,3,1,4)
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

    def forward(self, x, label, order):
        # Token j sees the previous value, current field identity and hypothesized class.
        prev = self.value(x[:,order[:-1]] + VOCAB*order[:-1])
        h = F.pad(prev, (0,0,1,0)) + self.field(order) + .35*self.label(label)[:,None,:]
        # Restore canonical order before applying field-specific heads and loss.
        canonical = self.body(h)[:,order.argsort()]
        scores = torch.bmm(canonical.transpose(0,1), self.head).transpose(0,1)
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


def nll(net, rows, classes, order):
    logits = net(rows, classes, order)
    return F.cross_entropy(logits.reshape(-1,VOCAB), rows.flatten(),
                           reduction="none").view_as(rows)


@torch.no_grad()
def predict(net, rows, order):
    net.eval()
    # log P(x | attrition) - log P(x | retention)
    cls = torch.arange(2, device=rows.device).repeat_interleave(len(rows))
    neg, pos = nll(net, rows.repeat(2,1), cls, order).float().sum(1).chunk(2)
    return neg-pos


def hybrid_loss(net, rows, targets, order, prior):
    # Both classes use identical rows and orders. Only the observed class
    # contributes to the generative loss. The contrast supplies the BCE logit.
    classes = torch.arange(2,device=rows.device).repeat_interleave(len(rows))
    costs = nll(net,rows.repeat(2,1),classes,order).float().sum(1)
    neg,pos = costs.chunk(2)
    generative = torch.where(targets.bool(),pos,neg).mean()/rows.size(1)
    supervised = F.binary_cross_entropy_with_logits(neg-pos+prior,targets.float())
    return generative + .25*supervised


def run_seed(seed, device_index=0):
    if HOSTED:
        torch.cuda.set_device(device_index)
    root = next(Path("/kaggle/input").rglob("playground-series-s6e12/train.csv")).parent if HOSTED else Path("data")
    out = Path("/kaggle/working") if HOSTED else Path("outputs/hybrid-smoke")
    out.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(seed)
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
    epochs = 12 if HOSTED else 2
    batch = 1024 if HOSTED else 128
    for k,(fit,valid) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(y,y)):
        rate = y[fit].mean()
        prior = math.log(rate/(1-rate))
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
                    order = torch.randperm(x.size(1), device=DEVICE)
                    if epoch < (10 if HOSTED else 1):
                        loss = nll(model,x[i],labels[i],order).mean()
                    else:
                        loss = hybrid_loss(model,x[i],labels[i],order,prior)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                scaler.step(optimizer)
                scaler.update()
                schedule.step()
            print(k,epoch,loss.item(),flush=True)
        ev = torch.tensor(np.r_[valid,np.arange(len(train),len(x))],device=DEVICE)
        with torch.autocast(device_type=DEVICE,enabled=HOSTED):
            rng = torch.Generator().manual_seed(seed*10+k)
            orders = []
            for _ in range(4 if HOSTED else 1):
                order = torch.randperm(x.size(1),generator=rng).to(DEVICE)
                orders.extend([order, order.flip(0)])
            scores = torch.zeros(len(ev),device=DEVICE)
            for order in orders:
                scores += torch.cat([predict(model,x[i],order) for i in ev.split(batch//2)])
            scores = (scores/len(orders)).cpu().numpy()
        assert np.isfinite(scores).all()
        oof[valid] = scores[:len(valid)]
        pred += scores[len(valid):]/5
        folds[valid] = k
        print("fold",k,roc_auc_score(y[valid],oof[valid]),flush=True)
    print("pooled",roc_auc_score(y,oof),flush=True)
    np.savez(out/f"seed-{seed}.npz",seed=seed,ids=train.id.to_numpy(),test_ids=test.id.to_numpy(),
             labels=y,folds=folds,oof=oof,test=pred)


if __name__ == "__main__":
    if HOSTED and torch.cuda.device_count() >= len(SEEDS):
        import multiprocessing as mp
        jobs = [mp.get_context("spawn").Process(target=run_seed,args=(seed,i))
                for i,seed in enumerate(SEEDS)]
        for job in jobs:
            job.start()
        for job in jobs:
            job.join()
        assert all(job.exitcode == 0 for job in jobs)
    else:
        for seed in SEEDS:
            run_seed(seed)

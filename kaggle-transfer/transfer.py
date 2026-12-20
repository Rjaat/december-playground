"""Transfer attention and gated MLP weights from Sofiya Maslennikova's CC0 GIRAFFE.
Source: kaggle.com/datasets/superduperspacezebra/s6e12-giraffe-pure-oof-bank
"""
import hashlib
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
D = 256
CHECKPOINT = "hybgen1m_pretrained_d256_6L.pt"
DIGEST = "2cb5f7050617d2d8a6eb08fa89b7f16cd7724496882d157d3014882582a7b153"


def read_weights():
    path = next(Path("/kaggle/input").rglob(CHECKPOINT)) if HOSTED else Path("data/giraffe20")/CHECKPOINT
    assert hashlib.sha256(path.read_bytes()).hexdigest()==DIGEST
    return torch.load(path, map_location="cpu", weights_only=True)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(D,3*D,bias=False)
        self.proj = nn.Linear(D,D,bias=False)
        self.f1 = nn.Linear(D,4*D,bias=False)
        self.f2 = nn.Linear(2*D,D,bias=False)

    def forward(self,x):
        b,l,_ = x.shape
        q,k,v = self.qkv(F.layer_norm(x,(D,))).view(b,l,3,8,32).permute(2,0,3,1,4)
        h = F.scaled_dot_product_attention(q,k,v)
        x = x+self.proj(h.transpose(1,2).reshape(b,l,D))
        gate,values = self.f1(F.layer_norm(x,(D,))).chunk(2,-1)
        return x+self.f2(F.silu(gate)*values)


class Classifier(nn.Module):
    def __init__(self,vocab,n_fields,weights):
        super().__init__()
        self.embedding = nn.Embedding(vocab,D)
        self.body = nn.Sequential(Block(),Block(),Block())
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D,1)
        self.linear = nn.Embedding(vocab,1)
        nn.init.zeros_(self.linear.weight)
        if weights is not None:
            for layer,j in zip(self.body,(1,3,5)):
                layer.load_state_dict({k:weights[f"blocks.{j}.{k}"] for k in layer.state_dict()},strict=True)
        self.scale = math.sqrt(n_fields)

    def forward(self,x):
        h = self.norm(self.body(self.embedding(x)))
        return (self.head(h).squeeze(-1)+self.linear(x).squeeze(-1)).sum(1)/self.scale


def encode(frame):
    assert not frame.isna().any().any()
    income = frame.pop("monthly_income")
    frame["hundreds"] = income//100
    frame["remainder"] = income%100
    cols = []
    start = 0
    for c in frame:
        codes,levels = pd.factorize(frame[c],sort=True)
        cols.append(codes+start)
        start += len(levels)
    return np.stack(cols,axis=1),start


def objective(score,labels):
    # Random within-batch comparisons on pairs with different outcomes.
    diff = labels-labels.roll(1)
    rank = F.softplus(-diff*(score-score.roll(1)))
    return F.binary_cross_entropy_with_logits(score,labels)+.2*(rank*diff.abs()).sum()/diff.abs().sum().clamp_min(1)


def run(transfer,index=0):
    if HOSTED:
        torch.cuda.set_device(index)
    else:
        torch.set_num_threads(3)
        torch.backends.mkldnn.enabled = False
    device = "cuda" if HOSTED else "cpu"
    root = next(Path("/kaggle/input").rglob("playground-series-s6e12/train.csv")).parent if HOSTED else Path("data")
    out = Path("/kaggle/working") if HOSTED else Path("outputs/transfer-smoke")
    out.mkdir(exist_ok=True,parents=True)
    train = pd.read_csv(root/"train.csv",nrows=None if HOSTED else 1000)
    test = pd.read_csv(root/"test.csv",nrows=None if HOSTED else 100)
    y = train.pop("attrition").eq("Yes").to_numpy(dtype=np.float32)
    raw,vocab = encode(pd.concat([train,test],ignore_index=True).drop(columns="id"))
    x = torch.tensor(raw,device=device)
    target = torch.tensor(y,device=device)
    weights = read_weights() if transfer else None
    name = "transfer" if transfer else "scratch"
    oof = np.full(len(y),np.nan)
    pred = np.zeros(len(test))
    folds = np.full(len(y),-1)
    epochs,batch = (8,1024) if HOSTED else (1,128)
    for k,(fit,v) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(y,y)):
        torch.manual_seed(2026+k)
        net = Classifier(vocab,x.size(1),weights).to(device)
        opt = torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.03)
        schedule = torch.optim.lr_scheduler.OneCycleLR(opt,.0003,epochs=epochs,
            steps_per_epoch=math.ceil(len(fit)/batch),pct_start=.2)
        scaler = torch.amp.GradScaler("cuda",enabled=HOSTED)
        tr = torch.tensor(fit,device=device)
        ev = torch.tensor(np.r_[v,len(y)+np.arange(len(test))],device=device)
        snapshots = []
        skipped = 0
        for epoch in range(epochs):
            net.train()
            for idx in tr[torch.randperm(len(tr),device=device)].split(batch):
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device,enabled=HOSTED):
                    loss = objective(net(x[idx]).float(),target[idx])
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                previous_scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    schedule.step()
                else:
                    skipped += 1
            if epoch in (epochs-3,epochs-1):
                net.eval()
                with torch.no_grad(),torch.autocast(device_type=device,enabled=HOSTED):
                    snapshots.append(torch.cat([net(x[i]).float() for i in ev.split(batch)]).cpu().numpy())
        scores = np.mean(snapshots,axis=0)
        assert np.isfinite(scores).all()
        oof[v] = scores[:len(v)]
        folds[v] = k
        pred += scores[len(v):]/5
        print(name,k,roc_auc_score(y[v],oof[v]),"skipped",skipped,flush=True)
    np.savez(out/f"{name}.npz",ids=train.id.to_numpy(),test_ids=test.id.to_numpy(),
             labels=y,folds=folds,oof=oof,test=pred)


if __name__=="__main__":
    if HOSTED and torch.cuda.device_count()>=2:
        import multiprocessing as mp
        jobs = [mp.get_context("spawn").Process(target=run,args=(flag,i))
                for i,flag in enumerate((True,False))]
        for job in jobs:
            job.start()
        for job in jobs:
            job.join()
        assert all(j.exitcode==0 for j in jobs)
    else:
        for flag in (True,False):
            run(flag)

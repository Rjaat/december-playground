"""Check transfer isolation, finite single-class loss and a fine-tuning step."""
import sys
sys.path.insert(0,"kaggle-transfer")
from transfer import torch, Classifier, read_weights, objective

torch.backends.mkldnn.enabled = False
torch.set_num_threads(3)
weights = read_weights()
torch.manual_seed(21)
control = Classifier(40,4,None)
torch.manual_seed(21)
model = Classifier(40,4,weights)
for key, value in model.state_dict().items():
    if key.startswith("body."):
        _,i,tail = key.split(".",2)
        assert torch.equal(value,weights[f"blocks.{2*int(i)+1}.{tail}"])
        assert not torch.equal(value,control.state_dict()[key])
    else:
        assert torch.equal(value,control.state_dict()[key])
rows = torch.arange(40).view(10,4)
target = torch.arange(10).remainder(2).float()
score = model(rows)
assert torch.isfinite(objective(score,torch.zeros_like(target)))
assert objective(2*target-1,target)<objective(1-2*target,target)
opt = torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=0.)
loss = objective(score,target)
loss.backward()
opt.step()
for layer,j in zip(model.body,(1,3,5)):
    for name,t in layer.named_parameters():
        assert torch.isfinite(t.grad).all()
        assert not torch.equal(t,weights[f"blocks.{j}.{name}"])
print("Passed: initialization, pair direction, single-class loss and fine-tuning")

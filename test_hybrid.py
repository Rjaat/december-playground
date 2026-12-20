"""Test loss decomposition and both class gradients on mixed labels."""
import sys
sys.path.insert(0,"kaggle-hybrid")
from hybrid import torch, Generator, hybrid_loss, F, nll, predict
torch.set_num_threads(3)
torch.backends.mkldnn.enabled = False
torch.manual_seed(7)
net = Generator([3,5,7])
x = torch.tensor([[1,2,4],[0,4,1],[2,1,3]])
targets = torch.tensor([0,1,1])
order = torch.tensor([2,0,1])
loss = hybrid_loss(net,x,targets,order,-1.5)
ref = nll(net,x,targets,order).mean()+.25*F.binary_cross_entropy_with_logits(
    predict(net,x,order)-1.5,targets.float())
torch.testing.assert_close(loss,ref)
loss.backward()
assert torch.isfinite(net.label.weight.grad).all()
assert (net.label.weight.grad.norm(dim=1)>0).all()
print("Hybrid loss and gradient checks passed")

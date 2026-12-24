import sys
sys.path.insert(0,'src')
import torch
import brownian_joint_curved as J
from train_joint_end_to_end import enable_joint_training
torch.set_num_threads(1);torch.manual_seed(610)
m=J.Model();m.load_state_dict(torch.load('results_brownian/joint_alpha_curved/model.pt',weights_only=False)['model']);y=J.simulate(4,610999)['y']
with torch.no_grad():before=m(y)
enable_joint_training(m)
with torch.no_grad():after=m(y)
assert all(torch.equal(x,z) for x,z in zip(before,after))
J.objective(m,y,4).backward()
for prefix in ['base.base.net.0','base.net.0','temporal.0','alpha_head.0','global_head.0','curve_head.0']:
 p=[p for n,p in m.named_parameters() if n.startswith(prefix)]
 assert p and all(t.grad is not None and torch.isfinite(t.grad).all() for t in p),prefix
 assert sum(t.grad.abs().sum() for t in p)>0,prefix
print('Forward unchanged; finite nonzero gradients reach all intended encoder stages: PASS')

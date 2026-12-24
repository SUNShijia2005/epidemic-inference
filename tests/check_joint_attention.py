import sys
sys.path.insert(0,'src')
import torch
import brownian_joint_conditional as C
import brownian_joint_attention as A
torch.set_num_threads(1);torch.manual_seed(1310)
y=C.J.simulate(3,1319999)['y']
base=C.Model();base.load_state_dict(torch.load('results_brownian/refinement_balanced_20261013/ordinary/model.pt',weights_only=False)['model'])
m=A.Model();missing,unexpected=m.load_state_dict(base.state_dict(),strict=False)
assert not unexpected and all(k.startswith('context_') for k in missing)
for a,b in zip(base(y),m(y)):torch.testing.assert_close(a,b,rtol=0,atol=0)
torch.manual_seed(33);before=C.objective(base,y,8)
torch.manual_seed(33);after=A.objective(m,y,8)
torch.testing.assert_close(before,after,rtol=0,atol=0)
after.backward();g=m.context_attention.out_proj.weight.grad
assert torch.isfinite(g).all() and g.abs().sum()>0
with torch.no_grad():m.context_attention.out_proj.weight.normal_(0,.002)
m.zero_grad();A.objective(m,y,8).backward()
g=m.context_attention.in_proj_weight.grad
assert torch.isfinite(g).all() and g.abs().sum()>0
single=m(y[:1]);batch=m(y)
for a,b in zip(single,batch):torch.testing.assert_close(a,b[:1],rtol=1e-4,atol=1e-4)
print('PASS: exact warm start, unchanged objective, attention gradients, case independence')

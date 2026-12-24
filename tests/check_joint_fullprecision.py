import sys
sys.path.insert(0,'src')
import torch
import brownian_joint_conditional as C
import brownian_joint_fullprecision as F
torch.set_num_threads(1);torch.manual_seed(111)
y=C.J.simulate(3,111999)['y'];a=C.Model();a.load_state_dict(torch.load('results_brownian/joint_conditional_20261013/conditional/model.pt',weights_only=False)['model']);b=F.Model();missing,unexpected=b.load_state_dict(a.state_dict(),strict=False)
assert not unexpected and all(k.startswith('precision_') for k in missing)
with torch.no_grad():
 for x,z in zip(a(y),b(y)):torch.testing.assert_close(x,z,rtol=1e-6,atol=1e-6)
torch.manual_seed(15);before=C.objective(a,y,8);torch.manual_seed(15);after=F.objective(b,y,8);torch.testing.assert_close(before,after)
after.backward();grad=b.precision_head[-1].weight.grad;assert torch.isfinite(grad).all() and grad.abs().sum()>0
with torch.no_grad():
 b.precision_head[-1].bias.normal_(0,.2);_,L,_,_=b(y);assert (L.diagonal(dim1=-2,dim2=-1)>0).all();torch.linalg.cholesky(L@L.transpose(-1,-2))
 p=F.predict(b,y);assert all(torch.isfinite(v).all() for v in p.values());assert (p['alpha_lo90']<p['alpha_hi90']).all()
print('Identity equivalence, objective, full precision gradients, positive definiteness and prediction: PASS')

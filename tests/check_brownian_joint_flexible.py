import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
import brownian_joint_flexible as J
import brownian_joint_coupled as C
from brownian_joint_elbo import objective
torch.set_num_threads(1);torch.manual_seed(193)
old=C.Model();old.load_state_dict(torch.load('results_brownian/joint_alpha_coupled/model.pt',weights_only=False)['model'])
m=J.Model();result=m.load_state_dict(old.state_dict(),strict=False)
assert all(k.startswith('global_head.') for k in result.missing_keys) and not result.unexpected_keys
y=J.simulate(3,193001)['y'];mu,L=m(y);om,ol=old(y)
torch.testing.assert_close(mu,om);torch.testing.assert_close(L,ol)
# Check gradients to newly introduced scale, mean and coupling outputs.
objective(m,y,8).backward();g=m.global_head[-1].weight.grad
assert torch.isfinite(g).all()
for start,end in [(0,121),(121,241),(241,362)]: assert g[start:end].abs().sum()>0
# Direct MVN calculation agrees with objective's exact Gaussian KL.
cov=torch.cholesky_inverse(L)
kl=.5*(cov.diagonal(dim1=-2,dim2=-1).sum(-1)+mu.square().sum(-1)-121+2*L.diagonal(dim1=-2,dim2=-1).log().sum(-1))
q=torch.distributions.MultivariateNormal(mu,precision_matrix=L@L.transpose(-1,-2))
p=torch.distributions.MultivariateNormal(torch.zeros_like(mu),torch.eye(121))
torch.testing.assert_close(kl,torch.distributions.kl_divergence(q,p),rtol=1e-4,atol=1e-4)
print('Warm-start equivalence, learned coupling/scales gradients, exact KL: PASS')

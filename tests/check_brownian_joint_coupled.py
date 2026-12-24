import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
import brownian_joint_coupled as C
from brownian_joint_elbo import objective
torch.set_num_threads(1);torch.manual_seed(187)
m=C.Model();m.load_state_dict(torch.load('results_brownian/joint_alpha/model.pt',weights_only=False)['model'])
y=C.simulate(3,187001)['y'];mu,U=m.parameters_for(y);_,L=m(y)
beta=C.B.log_path(mu[:,:120]).exp();a=(C.ALPHA_M+C.ALPHA_S*mu[:,120:]).exp()
c=torch.cat([C.to_w(C.ALPHA_S*(a/beta).clamp(max=5)/C.B.INITIAL_SD),torch.zeros_like(mu[:,:1])],1)
S=torch.eye(121).expand(3,-1,-1).clone();S[:,:,-1]+=c
basecov=torch.linalg.inv(m.eye+U@U.transpose(-1,-2));expected=S@basecov@S.transpose(-1,-2)
torch.testing.assert_close(torch.cholesky_inverse(L),expected,rtol=3e-4,atol=3e-5)
cov=torch.cholesky_inverse(L);kl=.5*(cov.diagonal(dim1=-2,dim2=-1).sum(1)+mu.square().sum(1)-121+2*L.diagonal(dim1=-2,dim2=-1).log().sum(1))
p=torch.distributions.MultivariateNormal(torch.zeros_like(mu),torch.eye(121));q=torch.distributions.MultivariateNormal(mu,covariance_matrix=cov)
torch.testing.assert_close(kl,torch.distributions.kl_divergence(q,p),rtol=1e-4,atol=1e-4)
loss=objective(m,y,4);loss.backward();assert all(torch.isfinite(p.grad).all() for p in m.alpha_head.parameters())
print('Centered joint shear covariance, exact KL and alpha gradients: PASS')

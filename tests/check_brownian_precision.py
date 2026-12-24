import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
import brownian_beta_vae as B
import brownian_precision_vae as P
torch.set_num_threads(1);torch.manual_seed(97)
m=P.Model();y=B.simulate(3,97010)['y'];mu,L=m(y)
cov=torch.cholesky_inverse(L)
q=torch.distributions.MultivariateNormal(mu,covariance_matrix=cov)
p=torch.distributions.MultivariateNormal(torch.zeros_like(mu),torch.eye(120))
kl=.5*(cov.diagonal(dim1=-2,dim2=-1).sum(-1)+mu.square().sum(-1)-120+2*L.diagonal(dim1=-2,dim2=-1).log().sum(-1))
torch.testing.assert_close(kl,torch.distributions.kl_divergence(q,p),rtol=1e-4,atol=1e-4)
eigen=torch.linalg.eigvalsh(cov)
assert eigen.max()<1.0001
assert ((eigen-1).abs()<1e-4).sum(-1).min()>=120-P.RANK
pred=P.predict(m,y);var=(m.A@cov@m.A.T).diagonal(dim1=-2,dim2=-1)
torch.testing.assert_close(pred['beta_mean'],(B.log_path(mu)+.5*var).exp())
loss=P.elbo(m,y,4);loss.backward()
assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in m.net.parameters())
print('Low-rank precision KL, untouched prior directions, path moments and gradients: PASS')

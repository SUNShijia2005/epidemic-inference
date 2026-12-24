import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
import brownian_beta_vae as B
import brownian_markov_vae as M
torch.set_num_threads(1);torch.manual_seed(17)
q0=M.prior_precision(torch.float64);mu=torch.randn(2,120,dtype=torch.float64)*.1
L=torch.linalg.cholesky(q0+torch.diag_embed(torch.rand_like(mu)*50))
cov,kl=M.stats(mu,L,q0)
p=torch.distributions.MultivariateNormal(torch.zeros_like(mu),precision_matrix=q0)
q=torch.distributions.MultivariateNormal(mu,covariance_matrix=cov)
torch.testing.assert_close(kl,torch.distributions.kl_divergence(q,p))
zero=torch.zeros_like(mu);priorL=torch.linalg.cholesky(q0).expand(2,-1,-1)
_,k=M.stats(zero,priorL,q0);assert k.abs().max()<1e-8
w=torch.randn(2,120);x=(B.log_path(w)-B.LOG_INITIAL)/B.INITIAL_SD
torch.testing.assert_close(M.to_w(x),w,rtol=1e-4,atol=1e-5)
m=M.Model();y=B.simulate(4,97001)['y'];loss=M.elbo(m,y,4);loss.backward()
assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in m.net.parameters())
r=M.predict(m,y);assert (r['beta_hi90']>r['beta_lo90']).all()
print('Markov precision, exact KL, prior recovery, coordinates and gradients: PASS')

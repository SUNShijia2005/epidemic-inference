"""Numerical checks for the trajectory prior, KL and posterior propagation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
import brownian_beta_vae as B

torch.set_num_threads(1);torch.manual_seed(9)
mu=torch.randn(3,B.DAYS)*.1;sd=torch.rand_like(mu)+.2;u=torch.randn(3,B.DAYS,B.RANK)*.05
q=torch.distributions.MultivariateNormal(mu,covariance_matrix=torch.diag_embed(sd.square())+u@u.transpose(-1,-2))
p=torch.distributions.MultivariateNormal(torch.zeros_like(mu),torch.eye(B.DAYS))
torch.testing.assert_close(B.kl(mu,sd,u),torch.distributions.kl_divergence(q,p),rtol=1e-5,atol=1e-4)
assert B.kl(torch.zeros_like(mu),torch.ones_like(sd),torch.zeros_like(u)).abs().max()<1e-5
w=torch.randn(10000,B.DAYS);paths=B.log_path(w)
assert abs(paths[:,0].var().item()-B.INITIAL_SD**2)<.003
assert abs(paths.diff(dim=1).var().item()-B.SIGMA**2)<.00005
zero=torch.zeros(2,B.DAYS)
expected=B.RHO*B.H.sir_incidence(torch.full((2,),.35),torch.full((2,),B.ALPHA))
torch.testing.assert_close(B.observation_mean(zero),expected.clamp_min(1e-6),rtol=3e-6,atol=1e-5)
d=B.simulate(8,991);model=B.Model();model.fit_scaler(d['y'])
loss=B.elbo(model,d['y']);loss.backward()
assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters())
result=B.predict(model,d['y'])
assert result['beta_mean'].shape==(8,120)
assert (result['beta_hi90']>result['beta_lo90']).all()
# Exact marginal variance propagation checked against a dense linear transform.
m,s,v=model(d['y']);a=torch.tril(torch.ones(120,120))*.05;a[:,0]=.25
cov=torch.diag_embed(s.square())+v@v.transpose(-1,-2)
lv=(a@cov@a.T).diagonal(dim1=-2,dim2=-1)
expected=(B.log_path(m)+.5*lv).exp()
torch.testing.assert_close(result['beta_mean'],expected)
print('Brownian prior, zero-increment SIR, exact Gaussian KL, path moments and ELBO gradients: PASS')

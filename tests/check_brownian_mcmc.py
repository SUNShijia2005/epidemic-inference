import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
import brownian_beta_vae as B
from brownian_mcmc import Posterior,diagnostics
torch.set_num_threads(1);torch.manual_seed(103)
y=B.simulate(6,103001)['y'].double()
w=(torch.randn(6,120,dtype=torch.float64)*.5).requires_grad_()
lp=B.H.nb_log_prob(y,B.observation_mean(w),w.new_tensor(B.H.NB_K)).sum(-1)-.5*w.square().sum(-1)
g=torch.autograd.grad(lp.sum(),w)[0]
compiled=Posterior(y.numpy());lpc,gc=compiled(w.detach().numpy())
np.testing.assert_allclose(gc,g.numpy(),rtol=1e-7,atol=1e-7)
# Differences must agree; C++ omits data-only NB constants.
v=w.detach().numpy()+.001
lpc2,_=compiled(v)
lp2=B.H.nb_log_prob(y,B.observation_mean(torch.tensor(v)),w.new_tensor(B.H.NB_K)).sum(-1)-.5*torch.tensor(v).square().sum(-1)
np.testing.assert_allclose(lpc2-lpc,(lp2-lp).detach().numpy(),rtol=1e-7,atol=1e-8)
rng=np.random.default_rng(1);x=rng.normal(size=(4,2000,3));R,E,T=diagnostics(x)
assert np.max(R)<1.01 and np.min(E)>4000 and np.min(T)>4000
x[0,:,0]+=2;R,_,_=diagnostics(x);assert R[0]>1.1
print('C++ SIR likelihood differences and gradients match PyTorch; rank Rhat/ESS checks: PASS')

from brownian_mcmc import leapfrog
def gaussian(v):
    precision=np.array([1.,2.,5.])
    return -.5*(v*v*precision).sum(1),-v*precision,v
v=rng.normal(size=(4,3));momentum=rng.normal(size=(4,3));lp,g,_=gaussian(v)
v1,p1,l1,g1,_=leapfrog(v,momentum,g,.1,20,gaussian)
v2,p2,_,_,_=leapfrog(v1,-p1,g1,.1,20,gaussian)
np.testing.assert_allclose(v2,v,rtol=1e-12,atol=1e-12)
np.testing.assert_allclose(p2,-momentum,rtol=1e-12,atol=1e-12)
e1=np.abs(l1-lp-.5*((p1*p1).sum(1)-(momentum*momentum).sum(1))).mean()
v3,p3,l3,_,_=leapfrog(v,momentum,g,.05,40,gaussian)
e2=np.abs(l3-lp-.5*((p3*p3).sum(1)-(momentum*momentum).sum(1))).mean()
assert e2<e1*.3
print('HMC leapfrog reversibility and second-order energy accuracy: PASS')

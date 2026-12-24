import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
import numpy as np
import brownian_beta_vae as B
from refine_brownian_posterior import Likelihood,Local,context
torch.set_num_threads(1);torch.manual_seed(121)
y=B.simulate(3,121001)['y'].double();w=torch.randn(3,120,dtype=torch.float64,requires_grad=True)*.2
post,c=context(y.numpy(),1)
ll=Likelihood.apply(w,post,c)
ref=B.H.nb_log_prob(y,B.observation_mean(w),w.new_tensor(10.)).sum(-1)
torch.testing.assert_close(ll,ref,rtol=1e-8,atol=1e-7)
g1=torch.autograd.grad(ll.sum(),w,retain_graph=True)[0];g2=torch.autograd.grad(ref.sum(),w)[0]
torch.testing.assert_close(g1,g2,rtol=1e-7,atol=1e-7)
mu=torch.randn(3,120,dtype=torch.float64)*.1;U=torch.randn(3,120,24,dtype=torch.float64)*.05
m=Local(mu,U);a,L=m();torch.testing.assert_close(a,mu)
p,c=context(y.numpy(),4);e=torch.randn(3,120,4,dtype=torch.float64)
m.objective(e,p,c).sum().backward()
assert torch.isfinite(m.delta.grad).all() and torch.isfinite(m.U.grad).all()
print('Observation likelihood values/autograd, exact initial family and local gradients: PASS')

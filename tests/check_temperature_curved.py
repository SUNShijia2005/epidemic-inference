"""Independent density/Jacobian and numerical integration checks for curved posterior."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from unittest.mock import patch
import numpy as np
import temperature_curved_vae as C
import temperature_beta_vae as T
import sir_hybrid_vae as H

torch.set_num_threads(1);torch.manual_seed(77)
mu=torch.tensor([[.3,-.2,.5]],dtype=torch.float64)
L=torch.tensor([[[.7,0,0],[.2,.8,0],[-.1,.25,.6]]],dtype=torch.float64)
c=torch.tensor([[.15,-.11,.09]],dtype=torch.float64)
u=mu[0]+L[0]@torch.tensor([.4,-.5,.2],dtype=torch.float64)
jac=torch.autograd.functional.jacobian(lambda x:C.transform(x[None,None],mu,L,c)[0,0],u)
torch.testing.assert_close(torch.linalg.det(jac),torch.tensor(1.,dtype=torch.float64))
q=torch.distributions.MultivariateNormal(mu,scale_tril=L)
base=q.sample((500000,));z=C.transform(base,mu,L,c)
logq=q.log_prob(base);logprior=torch.distributions.Normal(0.,1.).log_prob(z).sum(-1)
empirical=(logq-logprior).mean(0);se=(logq-logprior).std(0)/len(base)**.5
assert ((empirical-C.kl(mu,L,c)).abs()<6*se+1e-4).all(),(empirical,C.kl(mu,L,c),se)
torch.testing.assert_close(C.kl(mu,L,torch.zeros_like(c)),H.kl_mvn_std(mu,L))
torch.testing.assert_close(C.transform(base[:5],mu,L,torch.zeros_like(c)),base[:5])
y,t=T.observations(16,41002)
m=C.load_model('results_temperature/improvement/fresh/model.pt');parent=T.load_model('results_temperature/improvement/fresh/model.pt')
with torch.random.fork_rng():
 torch.manual_seed(19);a=C.elbo(m,y,t)
with torch.random.fork_rng():
 torch.manual_seed(19);b=T.elbo(parent,y,t)
torch.testing.assert_close(a,b);a.backward()
assert m.enc.curve_head.weight.grad.abs().sum()>0
assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
calls=[];h=m.enc.register_forward_hook(lambda *args:calls.append(1))
with patch.object(H,'sir_incidence',side_effect=AssertionError('No SIR or fitting allowed')):p=C.predict(m,y[:2],t[:2])
h.remove();assert len(calls)==1
exact=T.predict(parent,y[:2],t[:2])
for k in ['beta_mean','beta_lo90','beta_hi90','parameter_mean','parameter_lo90','parameter_hi90']:np.testing.assert_allclose(p[k],exact[k],rtol=.015,atol=.001)
print('PASS: Jacobian=1, independent density Monte Carlo validates analytic KL, zero curvature reproduces parent objective, finite nonzero curvature gradients, one-pass posterior integration agrees with exact Gaussian summaries.')

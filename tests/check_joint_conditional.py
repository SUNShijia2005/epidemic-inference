import sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
import brownian_joint_curved as J
import brownian_joint_conditional as C
torch.set_num_threads(1);torch.manual_seed(710)
old=J.Model();old.load_state_dict(torch.load('results_brownian/joint_end_to_end_20261012/joint/model.pt',weights_only=False)['model'])
m=C.Model();m.load_state_dict(old.state_dict(),strict=False);y=J.simulate(2,710999)['y']
torch.manual_seed(3);a=J.objective(old,y,8)
torch.manual_seed(3);b=C.objective(m,y,8)
torch.testing.assert_close(a,b,rtol=1e-5,atol=.002)
p=J.predict(old,y);q=C.predict(m,y)
for key in p:torch.testing.assert_close(p[key],q[key],rtol=1e-4,atol=1e-5)
# Nonzero covariance dependence, double precision independent Jacobian/KL checks.
m=m.double();y=y.double()
with torch.no_grad():m.conditional_head[-1].bias.copy_(torch.linspace(-.6,.5,16,dtype=torch.float64))
mu,L,k,s=m(y);cov,v,cross,pcov=C.components(mu,L,k,m.A)
base=torch.distributions.MultivariateNormal(mu,precision_matrix=L@L.transpose(-1,-2))
w=base.sample((60000,));z=C.transform(w,mu,cov,k,s,m.A)
zalpha=(w[:,:,120]-mu[None,:,120])/v.sqrt()[None]
logdet=zalpha.tanh()*s.sum(-1)[None]
values=base.log_prob(w)-logdet-torch.distributions.Normal(0.,1.).log_prob(z).sum(-1)
kl=C.exact_kl(mu,L,cov,k,s,pcov);se=values.std(0)/math.sqrt(len(w))
assert ((kl-values.mean(0)).abs()<5*se+.005).all(),(kl,values.mean(0),se)
x=w[0,0].detach().requires_grad_();jac=torch.autograd.functional.jacobian(lambda xx:C.transform(xx[None,None],mu[:1],cov[:1],k[:1],s[:1],m.A)[0,0],x)
torch.testing.assert_close(torch.linalg.slogdet(jac)[1],logdet[0,0],rtol=1e-7,atol=1e-7)
# Quadrature convergence of the KL correction.
oldnodes,oldweights=C._nodes,C._weights;C._nodes,C._weights=np.polynomial.hermite.hermgauss(128)
kl128=C.exact_kl(mu,L,cov,k,s,pcov);C._nodes,C._weights=oldnodes,oldweights
torch.testing.assert_close(kl,kl128,rtol=1e-5,atol=.0005)
# Direct conditional path variance agrees with marginal predictions via MC.
pp=C.predict(m,y);beta=C.B.log_path(z[:,:,:120]).exp()
mcmean=beta.mean(0);mcse=beta.std(0)/math.sqrt(len(beta))
assert ((pp['beta_mean']-mcmean).abs()<6*mcse+.001).all()
loss=C.objective(m,y,8);loss.backward();assert torch.isfinite(m.conditional_head[-1].bias.grad).all();assert m.conditional_head[-1].bias.grad.abs().sum()>0
print('Zero-scale equivalence, nonzero Jacobian, MC KL, quadrature, moments and gradients: PASS')

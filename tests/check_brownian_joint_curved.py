import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
import brownian_joint_curved as J
import brownian_joint_flexible as G
from brownian_joint_elbo import objective as gaussian_objective
torch.set_num_threads(1);torch.manual_seed(195)
g=G.Model();g.load_state_dict(torch.load('results_brownian/joint_alpha_coupled/model.pt',weights_only=False)['model'],strict=False)
m=J.Model();m.load_state_dict(g.state_dict(),strict=False)
y=J.simulate(2,195001)['y']
torch.manual_seed(7);a=gaussian_objective(g,y,8)
torch.manual_seed(7);b=J.objective(m,y,8)
torch.testing.assert_close(a,b)
b.backward();assert m.curve_head[-1].weight.grad.abs().sum()>0
p=J.predict(m,y);q=G.predict(g,y)
for key in p:torch.testing.assert_close(p[key].float(),q[key],rtol=2e-4,atol=2e-5)
# Verify analytic KL with nonzero curvature by Monte Carlo change of variables.
mu,L,k=m(y);cov=torch.cholesky_inverse(L);k=torch.randn_like(k)*.05
base=torch.distributions.MultivariateNormal(mu,precision_matrix=L@L.transpose(-1,-2))
w=base.sample((100000,));z=J.transform(w,mu,cov,k)
logp=torch.distributions.Normal(0.,1.).log_prob(z).sum(-1)
est=(base.log_prob(w)-logp).mean(0)
torch.testing.assert_close(J.exact_kl(mu,L,cov,k),est,rtol=.01,atol=.08)
# Transform Jacobian is triangular with determinant one.
v=w[0,0].detach().requires_grad_()
jac=torch.autograd.functional.jacobian(lambda x:J.transform(x[None,None],mu[:1],cov[:1],k[:1])[0,0],v)
torch.testing.assert_close(torch.linalg.det(jac),torch.tensor(1.))
print('Zero-curvature equivalence, moments/CDF, exact KL, unit Jacobian and gradients: PASS')
# Nonzero-curve fast decoder and torch decoder agree in value and gradients.
with torch.no_grad():m.curve_head[-1].bias.copy_(torch.linspace(-.2,.15,16))
m.zero_grad();torch.manual_seed(11);fast=J.objective(m,y,4,True);fast.backward();gf=m.curve_head[-1].bias.grad.clone()
m.zero_grad();torch.manual_seed(11);slow=J.objective(m,y,4,False);slow.backward();gs=m.curve_head[-1].bias.grad.clone()
torch.testing.assert_close(fast,slow,rtol=1e-5,atol=1e-3)
torch.testing.assert_close(gf,gs,rtol=2e-3,atol=1e-3)
print('Nonzero-curvature compiled/autodiff likelihood and gradients: PASS')
# Marginal integration calls the encoder once, with counts as its only input.
calls=[]
hook=m.register_forward_hook(lambda *args:calls.append(1))
pred=J.predict(m,y)
hook.remove();assert len(calls)==1
assert all(torch.isfinite(v).all() for v in pred.values())
assert (pred['beta_lo90']<pred['beta_hi90']).all()
print('Counts-only single encoder call and finite ordered intervals: PASS')

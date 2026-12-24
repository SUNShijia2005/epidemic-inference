import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
import brownian_joint_vae as J
from brownian_joint_elbo import Likelihood,objective
torch.set_num_threads(1);torch.manual_seed(181)
d=J.simulate(5,181001);y=d['y'].double();w=torch.randn(5,121,dtype=torch.float64,requires_grad=True)*.3
ll=Likelihood.apply(w,y);ref=J.B.H.nb_log_prob(y,J.observation_mean(w),w.new_tensor(10.)).sum(1)
torch.testing.assert_close(ll,ref,rtol=1e-8,atol=1e-6)
a=torch.autograd.grad(ll.sum(),w,retain_graph=True)[0];b=torch.autograd.grad(ref.sum(),w)[0]
torch.testing.assert_close(a,b,rtol=1e-7,atol=1e-7)
zero=torch.zeros(2,121);torch.testing.assert_close(J.observation_mean(zero),J.B.observation_mean(zero[:,:120]))
m=J.Model();loss=objective(m,d['y'],4);loss.backward()
assert all(torch.isfinite(p.grad).all() for p in m.alpha_head.parameters())
assert m.alpha_head[-1].bias.grad[0].abs()>0
r=J.predict(m,d['y']);assert r['alpha_mean'].shape==(5,) and r['beta_mean'].shape==(5,120)
assert (r['alpha_hi90']>r['alpha_lo90']).all()
# A nonzero alpha precision row creates joint dependence rather than a factorized posterior.
with torch.no_grad():m.alpha_head[-1].bias[1:]=.2
r=J.predict(m,d['y']);assert r['beta_alpha_log_correlation'].abs().max()>.01
print('Joint alpha decoder values/gradients, fixed-alpha limit, trainable alpha and cross-correlation: PASS')

# Check joint marginal propagation directly from latent covariance.
with torch.no_grad():
    mu,L=m(d['y']);cov=torch.cholesky_inverse(L)
    expected=(J.ALPHA_M+J.ALPHA_S*mu[:,120]+.5*J.ALPHA_S**2*cov[:,120,120]).exp()
torch.testing.assert_close(r['alpha_mean'],expected)
assert r['beta_alpha_log_correlation'].abs().max()<=1.00001
# Ordinary ELBO agrees for the analytic decoder and original PyTorch decoder.
torch.manual_seed(191);fast=objective(m,d['y'],4)
torch.manual_seed(191);slow=objective(m,d['y'],4,fast=False)
torch.testing.assert_close(fast,slow,rtol=1e-5,atol=1e-3)
calls=[];hook=m.register_forward_hook(lambda *args:calls.append(1));J.predict(m,d['y']);hook.remove()
assert len(calls)==1
print('Joint marginal moments, decoder fallback and single-pass prediction: PASS')

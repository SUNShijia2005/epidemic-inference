import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
import brownian_beta_vae as B
import brownian_precision_vae as P
import brownian_temporal_vae as T
from brownian_fast_elbo import objective,LogLikelihood
torch.set_num_threads(1);torch.manual_seed(133)
y=B.simulate(3,133001)['y'];m=T.Model()
m.base.load_state_dict(torch.load('results_brownian/precision/model.pt',weights_only=False)['model'])
a,l=m(y);b,k=m.base(y);torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-5);torch.testing.assert_close(l,k)
w=torch.randn(3,120,dtype=torch.float64,requires_grad=True)*.2
new=LogLikelihood.apply(w,y.double());old=B.H.nb_log_prob(y.double(),B.observation_mean(w),w.new_tensor(10.)).sum(1)
torch.testing.assert_close(new,old,rtol=1e-8,atol=1e-6)
ng=torch.autograd.grad(new.sum(),w,retain_graph=True)[0];og=torch.autograd.grad(old.sum(),w)[0]
torch.testing.assert_close(ng,og,rtol=1e-7,atol=1e-7)
loss=objective(m,y,4);loss.backward();assert all(torch.isfinite(p.grad).all() for p in m.temporal.parameters())
assert all(p.grad is None for p in m.base.parameters())
# Prediction performs one forward pass, with no optimizer or decoder call.
calls=[];hook=m.register_forward_hook(lambda *args:calls.append(1));r=T.predict(m,y);hook.remove()
assert len(calls)==1 and r['beta_mean'].shape==(3,120)
print('Temporal initialization, identical likelihood gradients, frozen backbone and one-pass inference: PASS')

import brownian_fast_elbo as F
torch.manual_seed(140);fast=F.objective(m,y,4)
F.FAST_AVAILABLE=False
torch.manual_seed(140);fallback=F.objective(m,y,4)
torch.testing.assert_close(fast,fallback,rtol=1e-5,atol=1e-3)
print('Compiled decoder and portable PyTorch ELBO agree: PASS')

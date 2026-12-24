"""Independent checks for the matched temperature experiment."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from unittest.mock import patch
import numpy as np
import torch
import temperature_beta_vae as T
import sir_hybrid_vae as H

torch.set_num_threads(1)
torch.manual_seed(91);state=torch.random.get_rng_state().clone()
d=T.simulate(6,123);assert torch.equal(state,torch.random.get_rng_state())
assert torch.equal(d['y'],T.simulate(6,123)['y'])
torch.testing.assert_close(d['beta'][:,0],d['theta'][:,0])
manual=d['theta'][:,0,None]*torch.exp(d['theta'][:,2,None]*(d['temperature']-d['temperature'][:,:1])/10)
torch.testing.assert_close(d['beta'],manual)
model=T.Model();torch.testing.assert_close(model.decode(d['z'],d['temperature']),d['mean'])
constant=d['z'].clone();constant[:,2]=0
theta=T.physical(constant)
torch.testing.assert_close(T.observation_mean(constant,d['temperature']),(.1*H.sir_incidence(theta[:,0],theta[:,1])).clamp(min=1e-6))
model.enc.fit_scaler(d['y'],d['temperature'])
mu,L=model.enc(d['y'],d['temperature'])
q=torch.distributions.MultivariateNormal(mu,scale_tril=L)
prior=torch.distributions.MultivariateNormal(torch.zeros_like(mu),torch.eye(3).expand(6,3,3))
torch.testing.assert_close(H.kl_mvn_std(mu,L),torch.distributions.kl_divergence(q,prior))
loss=T.elbo(model,d['y'],d['temperature']);loss.backward()
assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
assert model.enc.head.weight.grad[2].abs().sum()>0
calls=[];handle=model.enc.register_forward_hook(lambda *a:calls.append(1))
before={k:v.clone() for k,v in model.state_dict().items()}
with patch.object(H,'sir_incidence',side_effect=AssertionError('No SIR at inference')):
    pred=T.predict(model,d['y'],d['temperature'])
handle.remove();assert len(calls)==1
for k,v in model.state_dict().items():assert torch.equal(v,before[k])
draw=q.sample((40000,));physical=T.physical(draw)
paths=physical[:,:,0,None]*torch.exp(physical[:,:,2,None]*T.temperature_feature(d['temperature'])[None])
np.testing.assert_allclose(paths.mean(0).numpy(),pred['beta_mean'],rtol=.015)
np.testing.assert_allclose(pred['beta_mean'][:,0],pred['parameter_mean'][:,0],rtol=1e-6)
assert np.all(pred['beta_lo90']<=pred['beta_mean']) and np.all(pred['beta_mean']<=pred['beta_hi90'])
print('PASS: matched generator/decoder, independent temperature law, constant-beta limit, isolated RNG, exact KL, finite gradients, analytic beta(t) means, one-pass inference with no SIR or weight changes.')

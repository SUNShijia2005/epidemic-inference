"""Check teacher likelihood, parameter ordering, frozen single-pass test inference."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[3] / "src"))
from unittest.mock import patch
import torch
import encoder_posterior as D
import experiment_alpha as E
import sir_hybrid_vae as H

torch.set_num_threads(1)
y,_,_,_=E.make_data(3,9001)
r=D.numerical_targets(y,size=31,span=3.,return_marginals=True)
axis=torch.linspace(-3,3,31,dtype=torch.float64)
z=torch.stack(torch.meshgrid(axis,axis,indexing='ij'),-1).reshape(-1,2)
th=torch.exp(z.float()*torch.tensor([H.LOG_BETA_S,H.LOG_ALPHA_S])+torch.tensor([H.LOG_BETA_M,H.LOG_ALPHA_M]))
mean=(H.sir_incidence(th[:,0],th[:,1])*.1).clamp(min=1e-6).double()
ll=torch.stack([H.nb_log_prob(obs[None,:].double(),mean,torch.tensor(10.,dtype=torch.float64)).sum(1) for obs in y])
w=torch.softmax(ll-.5*z.square().sum(1),1)
expected=w@z
cov=torch.stack([((z-m).T*wi)@(z-m) for m,wi in zip(expected,w)])
torch.testing.assert_close(r['mu'].double(),expected,rtol=1e-5,atol=1e-6)
torch.testing.assert_close(r['cov'].double(),cov,rtol=1e-4,atol=1e-7)
model=D.DirectEncoder();model.fit_scaler(y)
mu,L=model(y)
kl=D.forward_kl(mu,L,mu,L@L.transpose(1,2))
torch.testing.assert_close(kl,torch.zeros_like(kl),atol=1e-5,rtol=0)
before={k:v.clone() for k,v in model.state_dict().items()}
calls=[]
hook=model.register_forward_hook(lambda *args:calls.append(1))
with patch.object(H,'sir_incidence',side_effect=AssertionError('SIR must not run at inference')),patch.object(D,'numerical_targets',side_effect=AssertionError('Grid must not run at inference')):
    pd=D.posterior_samples(model,y,n=20)
hook.remove()
assert len(calls)==1 and pd.shape==(20,3,2)
for k,v in model.state_dict().items():torch.testing.assert_close(v,before[k],rtol=0,atol=0)
assert len({D.TRAIN_SEED,D.VAL_SEED,D.TEST_SEED})==3
print('PASS: grid moments match NB likelihood; KL identity; inference uses exactly one encoder call, no SIR/grid or parameter updates; disjoint split seeds.')

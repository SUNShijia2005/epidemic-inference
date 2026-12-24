"""Validate two-parameter inference and exact generator/reference agreement."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[3] / "src"))
import torch
import experiment_alpha as E
import sir_hybrid_vae as H
from refine_alpha import refine

torch.set_num_threads(1)
y,truth,z,mean=E.make_data(5,3)
for scale in [0.,.5]:
    model=E.TwoParameterVAE(scale)
    mu,L,_,_=model.enc(torch.zeros(5,120))
    assert mu.shape==(5,2) and L.shape==(5,2,2)
    assert not model.log_k.requires_grad
    # Both start with zero neural correction.
    torch.testing.assert_close(model.decode(z,torch.zeros(5,model.z_res_dim)),mean.clamp(min=1e-6))
    before={k:v.clone() for k,v in model.state_dict().items()}
    x=(torch.log1p(y)-torch.log1p(y).mean())/torch.log1p(y).std()
    pd,posterior,_=refine(model,x,y,steps=2,samples=2)
    assert pd.shape==(2000,5,2) and torch.isfinite(posterior['mu']).all()
    for k,v in model.state_dict().items():torch.testing.assert_close(v,before[k],rtol=0,atol=0)
k=torch.tensor(10.,dtype=torch.float64);m=mean.clamp(min=1e-6).double()
fast=y.double()@(m.log()-(m+k).log()).T-k*(m+k).log().sum(1)[None,:]
full=torch.stack([H.nb_log_prob(obs.double()[None,:],m,k).sum(1) for obs in y])
torch.testing.assert_close(fast-fast[:,:1],full-full[:,:1],rtol=1e-9,atol=1e-8)
print('PASS: two physical parameters, fixed k, matched means, grid likelihood and frozen decoder during refinement.')

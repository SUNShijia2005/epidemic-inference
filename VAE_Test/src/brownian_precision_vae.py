"""Low-rank information posterior in whitened Brownian coordinates.
Precision I+UU^T only contracts a learned rank-24 subspace; remaining directions
retain prior variance. Not an exact posterior and no calibration guarantee.
"""
import torch
from contextlib import nullcontext
from torch import nn
import brownian_beta_vae as B
from brownian_markov_vae import to_w
RANK=24

class Model(nn.Module):
    def __init__(self):
        super().__init__();self.base=B.Model()
        for p in self.base.parameters():p.requires_grad_(False)
        self.net=nn.Sequential(nn.Linear(120,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,120+120*RANK))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        A=torch.tril(torch.ones(120,120))*B.SIGMA;A[:,0]=B.INITIAL_SD
        # Prior log-rate covariance directions at evenly spaced days.
        U=A[torch.linspace(0,119,RANK).long()].T
        U=U/U.norm(dim=0,keepdim=True)*2
        self.register_buffer('U0',U);self.register_buffer('A',A);self.register_buffer('eye',torch.eye(120))
    def parameters_for(self,y):
        with nullcontext() if getattr(self,'joint_training',False) else torch.no_grad():
            w,_,_=self.base(y);initial=(B.log_path(w)-B.LOG_INITIAL)/B.INITIAL_SD
        o=self.net((y.log1p()-self.base.center)/self.base.scale)
        mu=to_w(initial+o[:,:120])
        U=self.U0+o[:,120:].reshape(-1,120,RANK)
        return mu,U

    def forward(self,y):
        mu,U=self.parameters_for(y)
        L=torch.linalg.cholesky(self.eye+U@U.transpose(-1,-2))
        return mu,L

def elbo(model,y,draws=8):
    mu,L=model(y);cov=torch.cholesky_inverse(L)
    kl=.5*(cov.diagonal(dim1=-2,dim2=-1).sum(-1)+mu.square().sum(-1)-120+2*L.diagonal(dim1=-2,dim2=-1).log().sum(-1))
    e=torch.randn(len(y),120,draws)
    w=mu[None]+torch.linalg.solve_triangular(L.transpose(-1,-2),e,upper=True).permute(2,0,1)
    mean=B.observation_mean(w.reshape(-1,120))
    ll=B.H.nb_log_prob(y.repeat(draws,1),mean,y.new_tensor(B.H.NB_K)).sum(-1).reshape(draws,-1).mean(0)
    return (kl-ll).mean()

@torch.no_grad()
def predict(model,y):
    y=torch.as_tensor(y,dtype=torch.float32)
    if y.ndim==1:y=y[None]
    if y.ndim!=2 or y.shape[1]!=120 or not torch.isfinite(y).all() or (y<0).any():raise ValueError('Expected nonnegative finite counts (N,120)')
    outputs=[]
    for batch in y.split(32):
        mu,L=model(batch);cov=torch.cholesky_inverse(L)
        lm=B.log_path(mu);var=(model.A@cov@model.A.T).diagonal(dim1=-2,dim2=-1).clamp_min(0)
        outputs.append({'beta_mean':(lm+.5*var).exp(),'beta_lo90':(lm-1.644853627*var.sqrt()).exp(),'beta_hi90':(lm+1.644853627*var.sqrt()).exp()})
    return {k:torch.cat([o[k] for o in outputs]) for k in outputs[0]}

"""Gaussian trajectory posterior with Brownian precision + learned information.
Ordinary observation ELBO. Full-series smoothing; no trajectory supervision.
"""
import math
import torch
from torch import nn
import brownian_beta_vae as B


def prior_precision(dtype=torch.float32):
    a=torch.eye(B.DAYS,dtype=dtype)
    a[1:,:]-=torch.eye(B.DAYS,dtype=dtype)[:-1,:]
    a[1:]*=B.INITIAL_SD/B.SIGMA
    return a.T@a

class Model(nn.Module):
    def __init__(self):
        super().__init__();self.base=B.Model()
        for p in self.base.parameters():p.requires_grad_(False)
        self.net=nn.Sequential(nn.Linear(120,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,240))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        self.register_buffer('Q0',prior_precision())
    def forward(self,y):
        with torch.no_grad():
            wm,_,_=self.base(y)
            initial=(B.log_path(wm)-B.LOG_INITIAL)/B.INITIAL_SD
        o=self.net((y.log1p()-self.base.center)/self.base.scale)
        mu=initial+o[:,:120]
        tau=(o[:,120:]+math.log(10)).clamp(-8,9).exp()
        L=torch.linalg.cholesky(self.Q0+torch.diag_embed(tau))
        return mu,L


def stats(mu,L,Q0):
    cov=torch.cholesky_inverse(L)
    kl=.5*((cov*Q0).sum((-1,-2))+(mu*(mu@Q0)).sum(-1)-B.DAYS
        +2*L.diagonal(dim1=-2,dim2=-1).log().sum(-1)-2*(B.DAYS-1)*math.log(B.INITIAL_SD/B.SIGMA))
    return cov,kl


def to_w(x):
    return torch.cat([x[...,:1],x.diff(dim=-1)*(B.INITIAL_SD/B.SIGMA)],-1)


def elbo(model,y,draws=8):
    mu,L=model(y);_,kl=stats(mu,L,model.Q0)
    eps=torch.randn(len(y),B.DAYS,draws,device=y.device)
    x=mu[None]+torch.linalg.solve_triangular(L.transpose(-1,-2),eps,upper=True).permute(2,0,1)
    mean=B.observation_mean(to_w(x).reshape(-1,B.DAYS))
    ll=B.H.nb_log_prob(y.repeat(draws,1),mean,y.new_tensor(B.H.NB_K)).sum(-1).reshape(draws,-1).mean(0)
    return (kl-ll).mean()


@torch.no_grad()
def predict(model,y):
    y=torch.as_tensor(y,dtype=torch.float32)
    if y.ndim==1:y=y[None]
    if y.ndim!=2 or y.shape[1]!=B.DAYS or not torch.isfinite(y).all() or (y<0).any():
        raise ValueError('Expected finite nonnegative cases, shape (N,120) or (120,)')
    outputs=[]
    for batch in y.split(64):
        mu,L=model(batch);cov,_=stats(mu,L,model.Q0)
        lm=B.LOG_INITIAL+B.INITIAL_SD*mu;var=B.INITIAL_SD**2*cov.diagonal(dim1=-2,dim2=-1)
        outputs.append({'beta_mean':(lm+.5*var).exp(),'beta_lo90':(lm-1.644853627*var.sqrt()).exp(),
            'beta_hi90':(lm+1.644853627*var.sqrt()).exp()})
    return {k:torch.cat([o[k] for o in outputs]) for k in outputs[0]}

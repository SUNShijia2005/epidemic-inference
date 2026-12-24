"""Observation-only trajectory VAE; Brownian prior on log beta, daily grid.
Whitened increments have a diagonal + rank-8 Gaussian posterior.
All 120 observations enter inference (smoothing, not online filtering).
"""
import math
import torch
from torch import nn
import sir_hybrid_vae as H

DAYS=120
ALPHA=.2
RHO=.1
SIGMA=.05  # log-rate standard deviation per sqrt(day), fixed and known
INITIAL_SD=.25
LOG_INITIAL=math.log(.35)
RANK=8


def log_path(w):
    return LOG_INITIAL + INITIAL_SD*w[..., :1] + torch.cat(
        [torch.zeros_like(w[..., :1]), SIGMA*w[..., 1:].cumsum(-1)], -1)


def observation_mean(w):
    beta=log_path(w).exp()
    return (RHO*H.sir_incidence(torch.ones_like(beta[:,0]),
        torch.full_like(beta[:,0],ALPHA),beta_mod=beta)).clamp_min(1e-6)


@torch.no_grad()
def simulate(n,seed):
    g=torch.Generator().manual_seed(seed)
    w=torch.randn(n,DAYS,generator=g)
    mean=observation_mean(w)
    with torch.random.fork_rng():
        torch.manual_seed(seed+999)
        y=torch.distributions.NegativeBinomial(total_count=H.NB_K,
            logits=mean.log()-math.log(H.NB_K)).sample()
    return {'y':y,'beta':log_path(w).exp(),'mean':mean}


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('center',torch.zeros(DAYS))
        self.register_buffer('scale',torch.ones(DAYS))
        self.net=nn.Sequential(nn.Linear(DAYS,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),
            nn.Linear(256,DAYS*(2+RANK)))
        nn.init.normal_(self.net[-1].weight,std=.001)
        nn.init.zeros_(self.net[-1].bias)

    @torch.no_grad()
    def fit_scaler(self,y):
        self.center.copy_(y.log1p().mean(0))
        self.scale.copy_(y.log1p().std(0).clamp_min(.1))

    def forward(self,y):
        out=self.net((y.log1p()-self.center)/self.scale).reshape(-1,DAYS,2+RANK)
        return out[...,0],out[...,1].clamp(-6,1).exp(),out[...,2:]


def kl(mu,sd,u):
    v=u/sd[...,None]
    eye=torch.eye(RANK,device=u.device,dtype=u.dtype)
    logdet=2*sd.log().sum(-1)+torch.linalg.slogdet(eye+v.transpose(-1,-2)@v).logabsdet
    return .5*(mu.square().sum(-1)+sd.square().sum(-1)+u.square().sum((-1,-2))-DAYS-logdet)


def elbo(model,y,draws=4):
    mu,sd,u=model(y)
    e=torch.randn(draws,len(y),DAYS,device=y.device)
    r=torch.randn(draws,len(y),RANK,device=y.device)
    w=mu+sd*e+torch.einsum('btr,sbr->sbt',u,r)
    mean=observation_mean(w.reshape(-1,DAYS))
    ll=H.nb_log_prob(y.repeat(draws,1),mean,y.new_tensor(H.NB_K)).sum(-1).reshape(draws,-1).mean(0)
    return (kl(mu,sd,u)-ll).mean()


@torch.no_grad()
def predict(model,y):
    y=torch.as_tensor(y,dtype=torch.float32)
    if y.ndim==1:y=y[None]
    if y.ndim!=2 or y.shape[1]!=DAYS or not torch.isfinite(y).all() or (y<0).any():
        raise ValueError('Expected finite nonnegative cases, shape (120,) or (N,120)')
    mu,sd,u=model(y)
    weights=sd.new_full((DAYS,),SIGMA);weights[0]=INITIAL_SD
    lm=log_path(mu)
    variance=(sd*weights).square().cumsum(-1)+(u*weights[None,:,None]).cumsum(1).square().sum(-1)
    return {'beta_mean':(lm+.5*variance).exp(),'beta_lo90':(lm-1.644853627*variance.sqrt()).exp(),
        'beta_hi90':(lm+1.644853627*variance.sqrt()).exp()}

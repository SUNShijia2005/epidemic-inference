"""Joint unknown alpha and Brownian beta(t), single-forward observation-only VAE."""
import math
from contextlib import nullcontext
import torch
from torch import nn
from torch.nn import functional as F
import brownian_beta_vae as B
import brownian_temporal_vae as T
from brownian_markov_vae import to_w
D=121
ALPHA_M=math.log(.2)
ALPHA_S=.2

class Model(T.Model):
    def __init__(self):
        super().__init__()
        self.alpha_head=nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,25))
        nn.init.zeros_(self.alpha_head[-1].weight);nn.init.zeros_(self.alpha_head[-1].bias)
        self.A=F.pad(self.A,(0,1));self.eye=torch.eye(D)
    def temporal_context(self,h):
        return h
    def parameters_for(self,y):
        with nullcontext() if getattr(self,'joint_training',False) else torch.no_grad():
            mu,U=self.base.parameters_for(y)
        x=(B.log_path(mu)-B.LOG_INITIAL)/B.INITIAL_SD
        logy=y.log1p();scaled=(logy-self.base.base.center)/self.base.base.scale
        slope=F.pad(logy.diff(dim=1),(1,0))
        smooth=F.avg_pool1d(F.pad(logy[:,None],(3,3),mode='replicate'),7,stride=1)[:,0]
        cum=(y.cumsum(1)/B.RHO/B.H.N_POP).log1p()
        day=torch.linspace(-1,1,120,device=y.device).expand_as(y)
        total=y.sum(1,keepdim=True).log1p().expand_as(y)/10
        features=torch.stack([scaled,slope,smooth/5,cum,day,x,total],1)
        h=self.temporal_context(self.temporal[:-1](features));correction=self.temporal[-1](h).transpose(1,2)
        alpha=self.alpha_head(torch.cat([h.mean(-1),h.amax(-1)],1))
        mu=torch.cat([to_w(x+.1*correction[:,:,0]),alpha[:,:1]],1)
        U=torch.cat([U+.1*correction[:,:,1:],alpha[:,None,1:]],1)
        return mu,U


def observation_mean(w):
    beta=B.log_path(w[:,:120]).exp();alpha=(ALPHA_M+ALPHA_S*w[:,120]).exp()
    return (B.RHO*B.H.sir_incidence(torch.ones_like(alpha),alpha,beta_mod=beta)).clamp_min(1e-6)

@torch.no_grad()
def simulate(n,seed):
    g=torch.Generator().manual_seed(seed);w=torch.randn(n,D,generator=g)
    mean=observation_mean(w)
    with torch.random.fork_rng():
        torch.manual_seed(seed+999)
        y=torch.distributions.NegativeBinomial(total_count=B.H.NB_K,logits=mean.log()-math.log(B.H.NB_K)).sample()
    return {'y':y,'beta':B.log_path(w[:,:120]).exp(),'alpha':(ALPHA_M+ALPHA_S*w[:,120]).exp(),'mean':mean}

@torch.no_grad()
def predict(model,y):
    y=torch.as_tensor(y,dtype=torch.float32)
    if y.ndim==1:y=y[None]
    if y.ndim!=2 or y.shape[1]!=120 or len(y)==0 or not torch.isfinite(y).all() or (y<0).any():raise ValueError('Expected finite nonnegative counts (120,) or (N,120)')
    outputs=[]
    for batch in y.split(32):
        mu,L=model(batch);cov=torch.cholesky_inverse(L)
        lm=B.log_path(mu[:,:120]);lv=(model.A@cov@model.A.T).diagonal(dim1=-2,dim2=-1).clamp_min(0)
        am=ALPHA_M+ALPHA_S*mu[:,120];av=ALPHA_S**2*cov[:,120,120]
        cross=(model.A@cov[:,:,120,None]).squeeze(-1)*ALPHA_S
        outputs.append({'beta_mean':(lm+.5*lv).exp(),'beta_lo90':(lm-1.644853627*lv.sqrt()).exp(),
            'beta_hi90':(lm+1.644853627*lv.sqrt()).exp(),'alpha_mean':(am+.5*av).exp(),
            'alpha_lo90':(am-1.644853627*av.sqrt()).exp(),'alpha_hi90':(am+1.644853627*av.sqrt()).exp(),
            'beta_alpha_log_correlation':cross/(lv*av[:,None]).sqrt().clamp_min(1e-12)})
    return {k:torch.cat([o[k] for o in outputs]) for k in outputs[0]}

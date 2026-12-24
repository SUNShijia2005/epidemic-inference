"""Matched temperature-driven SIR VAE, a separate controlled experiment.

beta(t) = beta0 * exp(kappa * (temperature(t)-temperature(0))/10).
The temperature relation is specified, not learned as an unknown neural law.
Unknowns are beta0, alpha and kappa. rho=.1 and NB dispersion=10 are known.
Only observed cases and observed temperature enter the encoder/ELBO.
"""
import math
import numpy as np
import torch
from torch import nn
import sir_hybrid_vae as H

KAPPA_SD=.35
RHO=.1


def temperature_feature(temperature):
    return (temperature-temperature[:,:1])/10.


def physical(z):
    return torch.stack([torch.exp(H.LOG_BETA_M+H.LOG_BETA_S*z[...,0]),
                        torch.exp(H.LOG_ALPHA_M+H.LOG_ALPHA_S*z[...,1]),
                        KAPPA_SD*z[...,2]],dim=-1)


def beta_path(z,temperature):
    theta=physical(z)
    return theta[...,0,None]*torch.exp(theta[...,2,None]*temperature_feature(temperature))


def observation_mean(z,temperature):
    theta=physical(z)
    mod=torch.exp(theta[:,2,None]*temperature_feature(temperature))
    return (RHO*H.sir_incidence(theta[:,0],theta[:,1],beta_mod=mod)).clamp(min=1e-6)


@torch.no_grad()
def simulate(n,seed):
    g=torch.Generator().manual_seed(seed)
    z=torch.randn(n,3,generator=g)
    day=torch.arange(H.T_DAYS)[None,:].float()
    phase=2*math.pi*torch.rand(n,1,generator=g)
    amplitude=4+5*torch.rand(n,1,generator=g)
    period=140+80*torch.rand(n,1,generator=g)
    trend=6*(torch.rand(n,1,generator=g)-.5)
    temperature=20+amplitude*torch.sin(2*math.pi*day/period+phase)+trend*day/(H.T_DAYS-1)
    mean=observation_mean(z,temperature)
    # Isolate the observation RNG from training permutations and ELBO samples.
    with torch.random.fork_rng():
        torch.manual_seed(seed+999)
        y=torch.distributions.NegativeBinomial(total_count=H.NB_K,
            logits=mean.log()-math.log(H.NB_K)).sample()
    return {'y':y,'temperature':temperature,'theta':physical(z),'z':z,
            'beta':beta_path(z,temperature),'mean':mean}


def observations(n,seed):
    d=simulate(n,seed)
    return d['y'],d['temperature']


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('center',torch.zeros(360))
        self.register_buffer('scale',torch.ones(360))
        self.net=nn.Sequential(nn.Linear(360,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,128),nn.SiLU())
        self.head=nn.Linear(128,9)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        with torch.no_grad():self.head.bias[3:6].fill_(-1.5)

    def features(self,y,temperature):
        return torch.cat([torch.log1p(y),y.sqrt(),temperature_feature(temperature)],1)

    @torch.no_grad()
    def fit_scaler(self,y,temperature):
        f=self.features(y,temperature)
        self.center.copy_(f.mean(0));self.scale.copy_(f.std(0).clamp(min=.1))

    def forward(self,y,temperature):
        o=self.head(self.net((self.features(y,temperature)-self.center)/self.scale))
        L=torch.diag_embed(o[:,3:6].clamp(-6,2).exp())
        L=L.clone();L[:,1,0]=o[:,6];L[:,2,0]=o[:,7];L[:,2,1]=o[:,8]
        return o[:,:3],L


class Model(nn.Module):
    def __init__(self):
        super().__init__();self.enc=Encoder()

    def decode(self,z,temperature):
        return observation_mean(z,temperature)


def elbo(model,y,temperature,draws=8):
    if draws<2 or draws%2:raise ValueError('draws must be positive and even')
    mu,L=model.enc(y,temperature);n=len(y)
    eps=torch.randn(draws//2,n,3);eps=torch.cat([eps,-eps])
    z=mu[None]+torch.einsum('bij,sbj->sbi',L,eps)
    mean=model.decode(z.reshape(-1,3),temperature.repeat(draws,1))
    ll=H.nb_log_prob(y.repeat(draws,1),mean,y.new_tensor(H.NB_K)).sum(1).reshape(draws,n).mean(0)
    return (H.kl_mvn_std(mu,L)-ll).mean()


@torch.no_grad()
def predict(model,counts,temperature):
    y=torch.as_tensor(counts,dtype=torch.float32);temp=torch.as_tensor(temperature,dtype=torch.float32)
    if y.ndim==1:y=y[None]
    if temp.ndim==1:temp=temp[None]
    if y.shape!=temp.shape or y.ndim!=2 or y.shape[1]!=H.T_DAYS:
        raise ValueError('Cases and temperature must have matching (N,120) shapes.')
    if not torch.isfinite(y).all() or not torch.isfinite(temp).all() or (y<0).any():
        raise ValueError('Cases must be finite and nonnegative; temperature must be finite.')
    mu,L=model.enc(y,temp)  # exactly one encoder call; no SIR or fitting
    cov=L@L.transpose(1,2);q=1.6448536269514722
    f=temperature_feature(temp)
    A=torch.stack([torch.full_like(f,H.LOG_BETA_S),torch.zeros_like(f),KAPPA_SD*f],2)
    logmean=H.LOG_BETA_M+torch.einsum('bti,bi->bt',A,mu)
    logvar=torch.einsum('bti,bij,btj->bt',A,cov,A).clamp(min=0)
    bmean=(logmean+.5*logvar).exp();blo=(logmean-q*logvar.sqrt()).exp();bhi=(logmean+q*logvar.sqrt()).exp()
    s=y.new_tensor([H.LOG_BETA_S,H.LOG_ALPHA_S]);m=y.new_tensor([H.LOG_BETA_M,H.LOG_ALPHA_M])
    lm=m+s*mu[:,:2];lv=s.square()*cov.diagonal(dim1=1,dim2=2)[:,:2]
    means=torch.cat([(lm+.5*lv).exp(),KAPPA_SD*mu[:,2:3]],1)
    lo=torch.cat([(lm-q*lv.sqrt()).exp(),KAPPA_SD*(mu[:,2:3]-q*cov[:,2,2:3].sqrt())],1)
    hi=torch.cat([(lm+q*lv.sqrt()).exp(),KAPPA_SD*(mu[:,2:3]+q*cov[:,2,2:3].sqrt())],1)
    return {k:v.numpy() for k,v in {'beta_mean':bmean,'beta_lo90':blo,'beta_hi90':bhi,
            'parameter_mean':means,'parameter_lo90':lo,'parameter_hi90':hi,'mu':mu,'L':L}.items()}


def load_model(path):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    model=Model();model.load_state_dict(ck['model']);model.eval();return model

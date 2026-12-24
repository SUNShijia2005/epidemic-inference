"""Unit-Jacobian quadratic shear of a 3D Gaussian posterior; unchanged decoder."""
import math
import numpy as np
import torch
from torch import nn
import temperature_beta_vae as T
import sir_hybrid_vae as H

class Encoder(T.Encoder):
    def __init__(self):
        super().__init__();self.curve_head=nn.Linear(128,3)
        nn.init.zeros_(self.curve_head.weight);nn.init.zeros_(self.curve_head.bias)
    def forward(self,y,temperature):
        h=self.net((self.features(y,temperature)-self.center)/self.scale);o=self.head(h)
        L=torch.diag_embed(o[:,3:6].clamp(-6,2).exp()).clone()
        L[:,1,0]=o[:,6];L[:,2,0]=o[:,7];L[:,2,1]=o[:,8]
        v=L.square().sum(-1)
        c=.15*torch.tanh(self.curve_head(h))/(1+v[:,1:2]+v[:,2:3])
        return o[:,:3],L,c

class Model(T.Model):
    def __init__(self):
        super().__init__();self.enc=Encoder()

def transform(base,mu,L,c):
    cov=L@L.transpose(-1,-2);u=base-mu[None]
    g=c[None,:,0]*(u[:,:,1].square()-cov[None,:,1,1])+c[None,:,1]*(u[:,:,2].square()-cov[None,:,2,2])+c[None,:,2]*(u[:,:,1]*u[:,:,2]-cov[None,:,1,2])
    return torch.stack([base[:,:,0]+g,base[:,:,1],base[:,:,2]],-1)

def kl(mu,L,c):
    cov=L@L.transpose(-1,-2);v=cov[:,1,1];w=cov[:,2,2];s=cov[:,1,2]
    a,b,d=c.unbind(-1)
    eg2=2*a.square()*v.square()+2*b.square()*w.square()+d.square()*(v*w+s.square())+4*a*b*s.square()+4*a*d*v*s+4*b*d*w*s
    return H.kl_mvn_std(mu,L)+.5*eg2

def elbo(model,y,temp,draws=8):
    if draws<2 or draws%2:raise ValueError('draws must be even and >=2')
    mu,L,c=model.enc(y,temp);n=len(y)
    eps=torch.randn(draws//2,n,3);eps=torch.cat([eps,-eps])
    z=transform(mu[None]+torch.einsum('bij,sbj->sbi',L,eps),mu,L,c)
    mean=model.decode(z.reshape(-1,3),temp.repeat(draws,1))
    ll=H.nb_log_prob(y.repeat(draws,1),mean,y.new_tensor(H.NB_K)).sum(1).reshape(draws,n).mean(0)
    return (kl(mu,L,c)-ll).mean()

def load_model(path):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    m=Model();missing,unexpected=m.load_state_dict(ck['model'],strict=False)
    if unexpected or set(missing) not in [set(),{'enc.curve_head.weight','enc.curve_head.bias'}]:raise ValueError((missing,unexpected))
    m.eval();return m

@torch.no_grad()
def predict(model,counts,temperature,draws=4096):
    y=torch.as_tensor(counts,dtype=torch.float32);temp=torch.as_tensor(temperature,dtype=torch.float32)
    if y.ndim==1:y=y[None]
    if temp.ndim==1:temp=temp[None]
    if y.shape!=temp.shape or y.ndim!=2 or y.shape[1]!=120 or not torch.isfinite(y).all() or not torch.isfinite(temp).all() or (y<0).any():raise ValueError('Finite matching (N,120) observations required, counts nonnegative')
    mu,L,c=model.enc(y,temp) # only one encoder call; posterior sampling, not optimization
    eps=torch.quasirandom.SobolEngine(3,scramble=True,seed=61001).draw(draws).clamp(1e-7,1-1e-7)
    eps=math.sqrt(2)*torch.erfinv(2*eps-1)
    results={k:[] for k in ['beta_mean','beta_lo90','beta_hi90','parameter_mean','parameter_lo90','parameter_hi90']}
    for i in range(0,len(y),32):
        mm=mu[i:i+32];ll=L[i:i+32];cc=c[i:i+32]
        z=transform(mm[None]+torch.einsum('bij,sj->sbi',ll,eps),mm,ll,cc);theta=T.physical(z)
        beta=theta[:,:,0,None]*torch.exp(theta[:,:,2,None]*T.temperature_feature(temp[i:i+32])[None])
        for name,values in [('beta',beta),('parameter',theta)]:
            results[name+'_mean'].append(values.mean(0).numpy())
            results[name+'_lo90'].append(torch.quantile(values,.05,dim=0).numpy())
            results[name+'_hi90'].append(torch.quantile(values,.95,dim=0).numpy())
    return {**{k:np.concatenate(v) for k,v in results.items()},'mu':mu.numpy(),'L':L.numpy(),'curve':c.numpy()}

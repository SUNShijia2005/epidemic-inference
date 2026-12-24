"""Counts-only curved posterior with alpha-dependent conditional beta covariance.
A bounded, invertible path-coordinate scale; unchanged prior and SIR likelihood.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import ndtr
import brownian_joint_curved as J
from brownian_joint_curved import B,ALPHA_M,ALPHA_S,D,Likelihood
from brownian_markov_vae import to_w
from train_joint_end_to_end import enable_joint_training

class Model(J.Model):
    def __init__(self):
        super().__init__()
        self.conditional_head=nn.Sequential(nn.Linear(120,128),nn.SiLU(),nn.Linear(128,16))
        nn.init.zeros_(self.conditional_head[-1].weight);nn.init.zeros_(self.conditional_head[-1].bias)
        enable_joint_training(self)
    def forward(self,y):
        mu,L,k=super().forward(y)
        f=(y.log1p()-self.base.base.center)/self.base.base.scale
        s=.5*torch.tanh(F.interpolate(self.conditional_head(f)[:,None],size=120,mode='linear',align_corners=True)[:,0])
        return mu,L,k,s

_nodes,_weights=np.polynomial.hermite.hermgauss(32)

def components(mu,L,k,A):
    cov=torch.cholesky_inverse(L);v=cov[:,120,120]
    cross=cov[:,:120,120];conditional=cov[:,:120,:120]-cross[:,:,None]*cross[:,None,:]/v[:,None,None]
    pcov=A[:,:120]@conditional@A[:,:120].T
    return cov,v,cross,pcov

def transform(w,mu,cov,k,s,A):
    v=cov[:,120,120];da=w[:,:,120]-mu[None,:,120];z=da/v.sqrt()[None]
    slope=cov[:,:120,120]/v[:,None]
    residual=w[:,:,:120]-mu[None,:,:120]-da[:,:,None]*slope[None]
    path=residual@A[:,:120].T
    scaled=path*torch.exp(z.tanh()[:,:,None]*s[None])
    # to_w acts on log-path deviations / INITIAL_SD.
    scaled_w=torch.cat([scaled[...,:1]/A[0,0],scaled.diff(dim=-1)/A[1,1]],-1)
    mean=mu[None,:,:120]+da[:,:,None]*slope[None]+(da.square()-v[None])[:,:,None]*k[None]
    return torch.cat([mean+scaled_w,w[:,:,120:]],-1)

def exact_kl(mu,L,cov,k,s,pcov):
    base=J.exact_kl(mu,L,cov,k)
    nodes=mu.new_tensor(_nodes*math.sqrt(2)).tanh();weights=mu.new_tensor(_weights/math.sqrt(math.pi))
    # E log determinant = sum(s_i) E tanh(Z) = 0.
    # Only the expected conditional covariance trace changes in the prior KL.
    diag=pcov.diagonal(dim1=-2,dim2=-1);adj=pcov.diagonal(offset=1,dim1=-2,dim2=-1)
    d=(torch.expm1(2*s[:,:,None]*nodes)*weights).sum(-1)
    a=(torch.expm1((s[:,1:]+s[:,:-1])[:,:,None]*nodes)*weights).sum(-1)
    trace_delta=diag[:,0]*d[:,0]/B.INITIAL_SD**2
    trace_delta=trace_delta+(diag[:,1:]*d[:,1:]+diag[:,:-1]*d[:,:-1]-2*adj*a).sum(-1)/B.SIGMA**2
    return base+.5*trace_delta

def objective(model,y,draws=32):
    if draws<2 or draws%2:raise ValueError('Even draws required')
    mu,L,k,s=model(y);cov,v,cross,pcov=components(mu,L,k,model.A)
    eps=torch.randn(len(y),D,draws//2,dtype=mu.dtype,device=mu.device);eps=torch.cat([eps,-eps],-1)
    w=mu[None]+torch.linalg.solve_triangular(L.transpose(-1,-2),eps,upper=True).permute(2,0,1)
    w=transform(w,mu,cov,k,s,model.A).reshape(-1,D)
    ll=Likelihood.apply(w.contiguous(),y.repeat(draws,1)).reshape(draws,-1).mean(0)
    return (exact_kl(mu,L,cov,k,s,pcov)-ll).mean()

@torch.no_grad()
def predict(model,y,quadrature=256):
    y=torch.as_tensor(y,dtype=torch.float32)
    if y.ndim==1:y=y[None]
    if y.ndim!=2 or y.shape[1]!=120 or len(y)==0 or not torch.isfinite(y).all() or (y<0).any():raise ValueError('Expected finite nonnegative (N,120) counts')
    nodes,weights=np.polynomial.hermite.hermgauss(quadrature);weights/=np.sqrt(np.pi);z=np.sqrt(2)*nodes;outputs=[]
    for batch in y.split(16):
        mu,L,k,s=model(batch);cov=torch.cholesky_inverse(L)
        lm=B.log_path(mu[:,:120]).double().numpy();lv=(model.A@cov@model.A.T).diagonal(dim1=-2,dim2=-1).double().numpy()
        v=cov[:,120,120].double().numpy()[:,None];cross=(model.A@cov[:,:,120,None]).squeeze(-1).double().numpy()
        kp=(k@model.A[:,:120].T).double().numpy();s=s.double().numpy();b=cross/v;r=np.maximum(lv-cross**2/v,1e-12)
        t=np.sqrt(v)[...,None]*z;locations=lm[...,None]+b[...,None]*t+kp[...,None]*(t*t-v[...,None])
        sd=np.sqrt(r)[...,None]*np.exp(s[...,None]*np.tanh(z))
        mean=(np.exp(locations+.5*sd*sd)*weights).sum(-1)
        bounds=[]
        for quantile in [.05,.95]:
            low=(locations-10*sd).min(-1);high=(locations+10*sd).max(-1)
            for _ in range(36):
                mid=(low+high)*.5;cdf=(ndtr((mid[...,None]-locations)/sd)*weights).sum(-1)
                low=np.where(cdf<quantile,mid,low);high=np.where(cdf>=quantile,mid,high)
            bounds.append(np.exp((low+high)*.5))
        varlog=(sd*sd*weights).sum(-1)+cross**2/v+2*kp**2*v**2
        am=ALPHA_M+ALPHA_S*mu[:,120].double().numpy();av=ALPHA_S**2*v[:,0]
        outputs.append({'beta_mean':mean,'beta_lo90':bounds[0],'beta_hi90':bounds[1],
        'alpha_mean':np.exp(am+.5*av),'alpha_lo90':np.exp(am-1.644853627*np.sqrt(av)),'alpha_hi90':np.exp(am+1.644853627*np.sqrt(av)),
        'beta_alpha_log_correlation':cross*ALPHA_S/np.sqrt(varlog*av[:,None])})
    return {key:torch.from_numpy(np.concatenate([o[key] for o in outputs])) for key in outputs[0]}

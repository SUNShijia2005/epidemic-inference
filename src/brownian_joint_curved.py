"""Joint posterior with a learned quadratic alpha-to-beta transformation.
Unit Jacobian; exact KL to unchanged standard-normal generative coordinates.
"""
import numpy as np
from scipy.special import ndtr
from brownian_joint_flexible import *
from brownian_joint_flexible import Model as GaussianModel
from brownian_joint_elbo import Likelihood,LIBRARY

class Model(GaussianModel):
    def __init__(self):
        super().__init__()
        self.curve_head=nn.Sequential(nn.Linear(120,128),nn.SiLU(),nn.Linear(128,16))
        nn.init.zeros_(self.curve_head[-1].weight);nn.init.zeros_(self.curve_head[-1].bias)
    def forward(self,y):
        mu,L=super().forward(y)
        v=torch.cholesky_inverse(L)[:,120,120:121]
        f=(y.log1p()-self.base.base.center)/self.base.base.scale
        knots=self.curve_head(f)
        path=.2*torch.tanh(F.interpolate(knots[:,None],size=120,mode='linear',align_corners=True)[:,0])/(1+v)
        k=to_w(path)
        return mu,L,k

def transform(w,mu,cov,k):
    g=(w[:,:,120]-mu[None,:,120]).square()-cov[None,:,120,120]
    return torch.cat([w[:,:,:120]+g[:,:,None]*k[None],w[:,:,120:]],-1)

def exact_kl(mu,L,cov,k):
    base=.5*(cov.diagonal(dim1=-2,dim2=-1).sum(-1)+mu.square().sum(-1)-D+2*L.diagonal(dim1=-2,dim2=-1).log().sum(-1))
    return base+k.square().sum(-1)*cov[:,120,120].square()

def objective(model,y,draws=16,fast=True):
    if draws<2 or draws%2:raise ValueError('Even draws required')
    mu,L,k=model(y);cov=torch.cholesky_inverse(L)
    e=torch.randn(len(y),D,draws//2);e=torch.cat([e,-e],-1)
    w=mu[None]+torch.linalg.solve_triangular(L.transpose(-1,-2),e,upper=True).permute(2,0,1)
    w=transform(w,mu,cov,k).reshape(-1,D)
    if fast and LIBRARY.exists():ll=Likelihood.apply(w.contiguous(),y.repeat(draws,1))
    else:ll=B.H.nb_log_prob(y.repeat(draws,1),observation_mean(w),y.new_tensor(10.)).sum(1)
    return (exact_kl(mu,L,cov,k)-ll.reshape(draws,-1).mean(0)).mean()

@torch.no_grad()
def predict(model,y,quadrature=256):
    """One encoder call/batch, analytic moments and deterministic marginal CDFs."""
    y=torch.as_tensor(y,dtype=torch.float32)
    if y.ndim==1:y=y[None]
    if y.ndim!=2 or y.shape[1]!=120 or len(y)==0 or not torch.isfinite(y).all() or (y<0).any():raise ValueError('Expected nonnegative finite (N,120) counts')
    nodes,weights=np.polynomial.hermite.hermgauss(quadrature)
    weights=weights/np.sqrt(np.pi);outputs=[]
    for batch in y.split(16):
        mu,L,k=model(batch);cov=torch.cholesky_inverse(L)
        lm=B.log_path(mu[:,:120]).double().numpy()
        lv=(model.A@cov@model.A.T).diagonal(dim1=-2,dim2=-1).double().numpy()
        v=cov[:,120,120].double().numpy()[:,None]
        cross=(model.A@cov[:,:,120,None]).squeeze(-1).double().numpy()
        kp=(k@model.A[:,:120].T).double().numpy()
        b=cross/v;r=np.maximum(lv-cross**2/v,1e-12)
        den=1-2*kp*v
        if (den<=0).any():raise RuntimeError('Nonfinite posterior beta mean')
        mean=np.exp(lm-kp*v+.5*r+.5*v*b*b/den)/np.sqrt(den)
        t=np.sqrt(2*v)[...,None]*nodes
        locations=lm[...,None]+b[...,None]*t+kp[...,None]*(t*t-v[...,None])
        sd=np.sqrt(r)[...,None]
        logvar=lv+2*kp*kp*v*v
        bounds=[]
        for quantile in [.05,.95]:
            low=locations.min(-1)-10*np.sqrt(r);high=locations.max(-1)+10*np.sqrt(r)
            for _ in range(36):
                mid=(low+high)*.5
                cdf=(ndtr((mid[...,None]-locations)/sd)*weights).sum(-1)
                low=np.where(cdf<quantile,mid,low);high=np.where(cdf>=quantile,mid,high)
            bounds.append(np.exp((low+high)*.5))
        am=ALPHA_M+ALPHA_S*mu[:,120].double().numpy();av=ALPHA_S**2*v[:,0]
        outputs.append({'beta_mean':mean,'beta_lo90':bounds[0],'beta_hi90':bounds[1],
            'alpha_mean':np.exp(am+.5*av),'alpha_lo90':np.exp(am-1.644853627*np.sqrt(av)),
            'alpha_hi90':np.exp(am+1.644853627*np.sqrt(av)),
            'beta_alpha_log_correlation':cross*ALPHA_S/np.sqrt(logvar*av[:,None])})
    return {k:torch.from_numpy(np.concatenate([o[k] for o in outputs])) for k in outputs[0]}

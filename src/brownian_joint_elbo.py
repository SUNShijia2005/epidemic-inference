import ctypes
from pathlib import Path
import numpy as np
from scipy.special import gammaln
import torch
import brownian_joint_vae as J
LIBRARY=Path(__file__).resolve().parents[1]/'results_brownian/joint_core/core.dylib'
_LIB=None

def compiled(w,y):
    global _LIB
    # Validate before entering native code: C receives pointers without array bounds.
    w=np.ascontiguousarray(w,dtype=np.float64);y=np.ascontiguousarray(y,dtype=np.float64)
    if w.ndim!=2 or w.shape[1]!=J.D or y.shape!=(len(w),J.B.DAYS) or len(w)==0:
        raise ValueError('Expected nonempty latent (N,121) and matching counts (N,120) arrays')
    if not np.isfinite(w).all() or not np.isfinite(y).all() or (y<0).any():
        raise ValueError('Latents and counts must be finite; counts must be nonnegative')
    if _LIB is None:
        _LIB=ctypes.CDLL(str(LIBRARY));p=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        _LIB.joint_likelihood_batch.argtypes=[ctypes.c_int,p,p,p,p];_LIB.joint_likelihood_batch.restype=None
    lp=np.empty(len(w));g=np.empty_like(w);_LIB.joint_likelihood_batch(len(w),w,y,lp,g)
    lp+=(gammaln(y+10)-gammaln(y+1)-gammaln(10)+10*np.log(10)).sum(1)
    return lp,g

class Likelihood(torch.autograd.Function):
    @staticmethod
    def forward(ctx,w,y):
        lp,g=compiled(w.detach().numpy(),y.detach().numpy());ctx.save_for_backward(torch.as_tensor(g,dtype=w.dtype))
        return torch.as_tensor(lp,dtype=w.dtype)
    @staticmethod
    def backward(ctx,grad):
        g,=ctx.saved_tensors
        return grad[:,None]*g,None

def objective(model,y,draws=16,fast=True):
    if draws<2 or draws%2:raise ValueError('Even draws required')
    mu,L=model(y);cov=torch.cholesky_inverse(L)
    kl=.5*(cov.diagonal(dim1=-2,dim2=-1).sum(-1)+mu.square().sum(-1)-J.D+2*L.diagonal(dim1=-2,dim2=-1).log().sum(-1))
    e=torch.randn(len(y),J.D,draws//2);e=torch.cat([e,-e],-1)
    w=mu[None]+torch.linalg.solve_triangular(L.transpose(-1,-2),e,upper=True).permute(2,0,1)
    if fast and LIBRARY.exists():ll=Likelihood.apply(w.reshape(-1,J.D).contiguous(),y.repeat(draws,1))
    else:ll=J.B.H.nb_log_prob(y.repeat(draws,1),J.observation_mean(w.reshape(-1,J.D)),y.new_tensor(10.)).sum(1)
    return (kl-ll.reshape(draws,-1).mean(0)).mean()

"""Exact ordinary ELBO with verified analytic SIR likelihood gradients (CPU).
The C++ routine is only a numerical decoder, not a sampler or teacher.
"""
import numpy as np
import torch
from scipy.special import gammaln
from brownian_mcmc import Posterior
from pathlib import Path
import brownian_beta_vae as B
FAST_AVAILABLE=(Path(__file__).resolve().parents[1]/"results_brownian/mcmc/core.dylib").exists()

class LogLikelihood(torch.autograd.Function):
    @staticmethod
    def forward(ctx,w,y):
        wn=np.ascontiguousarray(w.detach().numpy(),dtype=np.float64)
        yn=np.ascontiguousarray(y.detach().numpy(),dtype=np.float64)
        lp,g=Posterior(yn)(wn)
        c=(gammaln(yn+10)-gammaln(yn+1)-gammaln(10)+10*np.log(10)).sum(1)
        ctx.save_for_backward(torch.as_tensor(g+wn,dtype=w.dtype))
        return torch.as_tensor(lp+.5*(wn**2).sum(1)+c,dtype=w.dtype)
    @staticmethod
    def backward(ctx,grad):
        derivative,=ctx.saved_tensors
        return grad[:,None]*derivative,None

def objective(model,y,draws=16):
    if draws<2 or draws%2:raise ValueError('Need even draws')
    mu,L=model(y);cov=torch.cholesky_inverse(L)
    kl=.5*(cov.diagonal(dim1=-2,dim2=-1).sum(-1)+mu.square().sum(-1)-120+2*L.diagonal(dim1=-2,dim2=-1).log().sum(-1))
    eps=torch.randn(len(y),120,draws//2,dtype=y.dtype);eps=torch.cat([eps,-eps],-1)
    w=mu[None]+torch.linalg.solve_triangular(L.transpose(-1,-2),eps,upper=True).permute(2,0,1)
    if FAST_AVAILABLE:
        ll=LogLikelihood.apply(w.reshape(-1,120).contiguous(),y.repeat(draws,1))
    else:
        mean=B.observation_mean(w.reshape(-1,120))
        ll=B.H.nb_log_prob(y.repeat(draws,1),mean,y.new_tensor(B.H.NB_K)).sum(-1)
    ll=ll.reshape(draws,-1).mean(0)
    return (kl-ll).mean()

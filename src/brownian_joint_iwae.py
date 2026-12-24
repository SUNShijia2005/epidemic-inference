"""IWAE-DReG training for the existing fixed-decoder conditional VAE.
No inference-time weighting. DReG applies only to encoder parameters here:
the SIR likelihood and prior contain no trainable generative parameters.
"""
import math
import torch
import brownian_joint_conditional as C

def draw(params,A,n):
 mu,L,k,s=params;cov=torch.cholesky_inverse(L)
 eps=torch.randn(len(mu),121,n,dtype=mu.dtype,device=mu.device)
 base=mu[None]+torch.linalg.solve_triangular(L.transpose(-1,-2),eps,upper=True).permute(2,0,1)
 return C.transform(base,mu,cov,k,s,A),base

def logq(params,A,w):
 mu,L,k,s=params;cov=torch.cholesky_inverse(L);v=cov[:,120,120]
 da=w[:,:,120]-mu[None,:,120];z=da/v.sqrt()[None]
 slope=cov[:,:120,120]/v[:,None]
 loc=mu[None,:,:120]+da[:,:,None]*slope[None]+(da.square()-v[None])[:,:,None]*k[None]
 path=(w[:,:,:120]-loc)@A[:,:120].T
 path=path*torch.exp(-z.tanh()[:,:,None]*s[None])
 residual=torch.cat([path[...,:1]/A[0,0],path.diff(dim=-1)/A[1,1]],-1)
 centered=torch.cat([da[:,:,None]*slope[None]+residual,da[:,:,None]],-1)
 standardized=torch.einsum('bij,sbi->sbj',L,centered)
 return L.diagonal(dim1=-2,dim2=-1).log().sum(-1)[None]-.5*standardized.square().sum(-1)-.5*121*math.log(2*math.pi)-z.tanh()*s.sum(-1)[None]

def logweights(model,y,n,detach_density=False):
 params=model(y);w,_=draw(params,model.A,n)
 density_params=tuple(p.detach() for p in params) if detach_density else params
 q=logq(density_params,model.A,w)
 ll=C.Likelihood.apply(w.reshape(-1,121).contiguous(),y.repeat(n,1)).reshape(n,-1)
 prior=-.5*w.square().sum(-1)-.5*121*math.log(2*math.pi)
 return ll+prior-q

def objective(model,y,draws=64):
 # Stop explicit density-parameter gradients, retain gradients through samples.
 lw=logweights(model,y,draws,detach_density=True)
 weights=lw.detach().softmax(0)
 surrogate=-(weights.square()*lw).sum(0).mean()
 bound=-(torch.logsumexp(lw.detach(),0)-math.log(draws)).mean()
 # Value is the actual negative IWAE bound, gradient is DReG.
 return surrogate-surrogate.detach()+bound

def wake_objective(model,y,draws=64):
 # Encoder-only reweighted wake update. Samples and normalized p/q weights
 # are held fixed; only the density of the original VAE is differentiated.
 params=model(y)
 with torch.no_grad():
  w,_=draw(tuple(p.detach() for p in params),model.A,draws)
  ll=C.Likelihood.apply(w.reshape(-1,121).contiguous(),y.repeat(draws,1)).reshape(draws,-1)
  prior=-.5*w.square().sum(-1)-.5*121*math.log(2*math.pi)
 q=logq(params,model.A,w)
 weights=(ll+prior-q.detach()).softmax(0)
 return -(weights*q).sum(0).mean()

@torch.no_grad()
def validation(model,y,draws=256):
 with torch.random.fork_rng():
  torch.manual_seed(1420002)
  total=0.;ess=[]
  for b in y.split(16):
   lw=logweights(model,b,draws);total-=(torch.logsumexp(lw,0)-math.log(draws)).sum().item()
   ess.append(1/lw.softmax(0).square().sum(0))
  return total/len(y),torch.cat(ess)

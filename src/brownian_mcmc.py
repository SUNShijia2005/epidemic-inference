"""Preconditioned HMC: observation likelihood + white Brownian prior only."""
import ctypes,json,time
from pathlib import Path
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[1]

class Posterior:
    def __init__(self,y):
        self.y=np.ascontiguousarray(y,dtype=np.float64)
        self.lib=ctypes.CDLL(str(ROOT/'results_brownian/mcmc/core.dylib'))
        p=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        self.lib.posterior_batch.argtypes=[ctypes.c_int,p,p,p,p];self.lib.posterior_batch.restype=None
    def __call__(self,w):
        w=np.ascontiguousarray(w,dtype=np.float64);lp=np.empty(len(w));grad=np.empty_like(w)
        self.lib.posterior_batch(len(w),w,self.y,lp,grad)
        return lp,grad


def split(x):
    n=x.shape[1]//2
    return np.concatenate([x[:,:n],x[:,-n:]],axis=0)

def ranknorm(x):
    ranks=rankdata(x.reshape(-1,x.shape[-1]),axis=0)
    return ndtri((ranks-.375)/(len(ranks)+.25)).reshape(x.shape)

def rhat(x):
    n=x.shape[1];W=x.var(axis=1,ddof=1).mean(0);between=n*x.mean(1).var(0,ddof=1)
    return np.sqrt(((n-1)/n*W+between/n)/W)

def ess(x):
    chains,n,d=x.shape
    centered=x-x.mean(1,keepdims=True)
    fft=np.fft.rfft(centered,n=2*n,axis=1)
    acov=np.fft.irfft(fft*np.conj(fft),n=2*n,axis=1)[:,:n]/n
    W=acov[:,0].mean(0)*n/(n-1)
    varplus=W*(n-1)/n+x.mean(1).var(0,ddof=1)
    rho=1-(W[None]-acov.mean(0))/varplus[None];rho[0]=1
    pairs=rho[:n//2*2].reshape(-1,2,d).sum(1)
    # Geyer initial positive / monotone sequence, dimension by dimension.
    positive=np.cumprod(pairs>0,axis=0).astype(bool)
    pairs=np.where(positive,pairs,0);pairs=np.minimum.accumulate(pairs,axis=0)
    tau=np.maximum(-1+2*pairs.sum(0),1/np.log10(chains*n))
    return np.minimum(chains*n/tau,chains*n)

def diagnostics(x):
    s=split(x);z=ranknorm(s);fold=ranknorm(np.abs(s-np.median(s,axis=(0,1))))
    R=np.maximum(rhat(z),rhat(fold));bulk=ess(z)
    q=np.quantile(s,[.05,.95],axis=(0,1));tail=np.minimum(ess((s<=q[0]).astype(float)),ess((s<=q[1]).astype(float)))
    return R,bulk,tail


def leapfrog(v,p,g,eps,steps,target):
    v=v.copy();p=p.copy();p+=.5*eps*g
    for j in range(steps):
        v+=eps*p;lp,g,w=target(v)
        if j<steps-1:p+=eps*g
    p+=.5*eps*g
    return v,p,lp,g,w


def sample(y,mu,A,out,warmup=1000,draws=2000,seed=101):
    # layout: chain-major, then case. Fixed linear transform w=mu+A*v.
    rng=np.random.default_rng(seed);chains=4;cases=len(y);n=chains*cases
    post=Posterior(np.tile(y,(chains,1)));mu=np.tile(mu,(chains,1));A=np.tile(A,(chains,1,1))
    v=rng.normal(size=(n,120))*np.repeat([1.,2.,4.,8.],cases)[:,None]
    def target(v):
        w=mu+np.einsum('bij,bj->bi',A,v)
        lp,g=post(w);return lp,np.einsum('bij,bi->bj',A,g),w
    lp,g,w=target(v);step=np.full(n,.1);logbar=np.log(step);accepts=[];div=np.zeros(n,int);history=[];samples=[];logps=[]
    start=time.time()
    for it in range(warmup+draws):
        p=rng.normal(size=v.shape);p0=p.copy();eps=step[:,None]
        leaps=int(rng.integers(10,31))
        vv,p,lnew,gg,ww=leapfrog(v,p,g,eps,leaps,target)
        delta=lnew-lp-.5*(np.square(p).sum(1)-np.square(p0).sum(1))
        prob=np.exp(np.minimum(delta,0));prob=np.where(np.isfinite(prob),prob,0)
        take=rng.random(n)<prob
        v[take]=vv[take];lp[take]=lnew[take];g[take]=gg[take];w[take]=ww[take]
        if it<warmup:
            rate=.05/(1+it/100)**.5
            step=np.clip(step*np.exp(rate*(prob-.8)),.0001,.8)
            weight=(it+1)**(-.75);logbar=(1-weight)*logbar+weight*np.log(step)
            if it==warmup-1:step=np.exp(logbar)
        else:
            samples.append(w.astype(np.float32).reshape(chains,cases,120).copy());logps.append(lp.reshape(chains,cases).copy())
            accepts.append(prob);div+=(~np.isfinite(delta))|(np.abs(delta)>1000)
        if (it+1)%250==0:
            row={'iteration':it+1,'seconds':time.time()-start,'step_min':step.min(),'step_max':step.max(),'acceptance':prob.mean()}
            history.append(row);print(row,flush=True);(out/'progress.json').write_text(json.dumps(history,indent=2))
    array=np.stack(samples,axis=1);logps=np.stack(logps,axis=1)
    np.savez_compressed(out/'samples.npz',w=array,logp=logps,step=step,acceptance=np.mean(accepts,axis=0),divergences=div)
    return array,logps

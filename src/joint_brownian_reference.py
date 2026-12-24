"""Same-model HMC reference for unknown alpha AND Brownian beta(t).
A frozen VAE supplies numerical preconditioning only; target is likelihood*prior.
No parameter truths are accepted by sampling functions. Never a training teacher.
"""
import argparse,ctypes,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
import brownian_joint_curved as J
from brownian_joint_elbo import LIBRARY
from brownian_mcmc import diagnostics,leapfrog

class JointPosterior:
    def __init__(self,y):
        self.y=np.ascontiguousarray(y,dtype=np.float64)
        if self.y.ndim!=2 or self.y.shape[1]!=120:raise ValueError('Expected counts (N,120)')
        self.lib=ctypes.CDLL(str(LIBRARY))
        p=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        self.lib.joint_likelihood_batch.argtypes=[ctypes.c_int,p,p,p,p]
        self.lib.joint_likelihood_batch.restype=None
    def __call__(self,w):
        w=np.ascontiguousarray(w,dtype=np.float64)
        if w.shape!=(len(self.y),121):raise ValueError('Latents must match observations')
        valid=np.isfinite(w).all(1);safe=np.where(valid[:,None],w,0.)
        lp=np.empty(len(w));g=np.empty_like(w)
        self.lib.joint_likelihood_batch(len(w),safe,self.y,lp,g)
        with np.errstate(over='ignore',invalid='ignore'):
            lp-=.5*np.square(safe).sum(1);g-=safe
        valid &=np.isfinite(lp)&np.isfinite(g).all(1)
        lp[~valid]=-np.inf;g[~valid]=0.
        return lp,g


def sample(y,mu,A,out,warmup=1500,draws=3000,seed=520101,step_scale=1.,posterior_factory=None):
    rng=np.random.default_rng(seed);chains=4;cases=len(y);n=chains*cases
    post=(posterior_factory or JointPosterior)(np.tile(y,(chains,1)))
    mu=np.tile(mu,(chains,1));A=np.tile(A,(chains,1,1))
    v=rng.normal(size=(n,121))*np.repeat([.5,1.,1.5,2.],cases)[:,None]
    v[:,120]+=np.repeat([-2.,-.5,.5,2.],cases)
    def target(v):
        w=mu+np.einsum('bij,bj->bi',A,v)
        lp,g=post(w)
        return lp,np.einsum('bij,bi->bj',A,g),w
    lp,g,w=target(v)
    if not np.isfinite(lp).all():raise RuntimeError('Invalid initial state')
    step=np.full(n,.08);logbar=np.log(step);history=[];accept=[];div=np.zeros(n,dtype=int)
    samples=[];logps=[];start=time.time()
    for it in range(warmup+draws):
        p0=rng.normal(size=v.shape)
        scale=step_scale if it>=warmup else 1.
        leaps=int(rng.integers(max(10,round(10/scale)),max(31,round(30/scale)+1)))
        vv,p,lnew,gg,ww=leapfrog(v,p0,g,step[:,None],leaps,target)
        with np.errstate(over='ignore',invalid='ignore'):
            delta=lnew-lp-.5*(np.square(p).sum(1)-np.square(p0).sum(1))
        prob=np.where(np.isfinite(delta),np.exp(np.minimum(delta,0)),0.)
        take=rng.random(n)<prob
        v[take]=vv[take];lp[take]=lnew[take];g[take]=gg[take];w[take]=ww[take]
        if it<warmup:
            rate=.05/(1+it/100)**.5
            step=np.clip(step*np.exp(rate*(prob-.85)),.0001,.6)
            weight=(it+1)**(-.75);logbar=(1-weight)*logbar+weight*np.log(step)
            if it==warmup-1:step=np.exp(logbar)*step_scale
        else:
            samples.append(w.astype(np.float32).reshape(chains,cases,121).copy())
            logps.append(lp.reshape(chains,cases).copy());accept.append(prob)
            div+=(~np.isfinite(delta))|(np.abs(delta)>1000)
        if (it+1)%250==0:
            row={'iteration':it+1,'seconds':time.time()-start,'step_min':float(step.min()),'step_max':float(step.max()),'mean_acceptance':float(prob.mean())}
            history.append(row);print(row,flush=True);(out/'progress.json').write_text(json.dumps(history,indent=2))
    arr=np.stack(samples,axis=1);logps=np.stack(logps,axis=1)
    np.savez_compressed(out/'samples.npz',w=arr,logp=logps,acceptance=np.mean(accept,axis=0),divergences=div,step=step)
    return arr,logps,div


def diagnose(arr,logps,div):
    rows=[]
    for case in range(arr.shape[2]):
        z=arr[:,:,case].astype(np.float64)
        logbeta=np.log(.35)+.25*z[:,:,:1]+np.concatenate([np.zeros_like(z[:,:,:1]),.05*np.cumsum(z[:,:,1:120],axis=-1)],axis=-1)
        logratio=logbeta-(np.log(.2)+.2*z[:,:,120:121])
        x=np.concatenate([z,logbeta,logratio,logps[:,:,case,None]],axis=-1)
        r,b,t=diagnostics(x)
        row={'case':case,'max_rhat':float(r.max()),'min_bulk_ess':float(b.min()),'min_tail_ess':float(t.min()),'alpha_rhat':float(r[120]),'alpha_bulk_ess':float(b[120]),'alpha_tail_ess':float(t[120]),'divergences':int(div.reshape(4,-1)[:,case].sum())}
        row['passed']=bool(row['max_rhat']<1.01 and row['min_bulk_ess']>=400 and row['min_tail_ess']>=400 and row['divergences']==0)
        rows.append(row)
    return {'criteria':'rank/folded split Rhat<1.01, bulk/tail ESS>=400, zero post-warmup |delta H|>1000 or nonfinite transitions; all latents, log-beta days, log(beta/alpha) days and log posterior checked','cases':rows,'all_passed':all(r['passed'] for r in rows)}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='results_brownian/joint_reference_20261012');ap.add_argument('--warmup',type=int,default=1500);ap.add_argument('--draws',type=int,default=3000);ap.add_argument('--step-scale',type=float,default=1.);a=ap.parse_args()
    if not 0<a.step_scale<=1:raise ValueError('step-scale must be in (0,1]')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    path=Path('results_brownian/joint_alpha_curved/model.pt');digest=hashlib.sha256(path.read_bytes()).hexdigest()
    m=J.Model();m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval()
    data=J.simulate(32,520001)
    # Reference sampler below is given only counts and encoder preconditioning.
    y=data['y'];np.save(out/'observations.npy',y.numpy())
    np.savez_compressed(out/'truth_for_later_evaluation.npz',beta=data['beta'].numpy(),alpha=data['alpha'].numpy())
    del data
    with torch.no_grad():mu,L,k=m(y)
    mu=mu.double().numpy();L=L.double()
    A=torch.linalg.solve_triangular(L.transpose(-1,-2),torch.eye(121,dtype=torch.float64).expand(len(y),-1,-1),upper=True).numpy()
    np.savez_compressed(out/'preconditioner.npz',mu=mu,A=A)
    pred=J.predict(m,y);np.savez_compressed(out/'vae_predictions.npz',**{k:v.numpy() for k,v in pred.items()})
    protocol={'target':'Same 121-dimensional unknown-alpha Brownian-beta model, same 2-step SIR likelihood, rho=.1,k=10, priors unchanged','cases':32,'simulation_seed':520001,'chains':4,'warmup':a.warmup,'draws':a.draws,'chain_seed':520101,'production_step_scale':a.step_scale,'source_checkpoint':str(path),'checkpoint_sha256':digest,'preconditioner':'frozen VAE Gaussian base covariance, linear invertible transform only; constant Jacobian. Curvature not used in target. No approximate-posterior density in target.','truth_used_for_initialization_or_sampling':False,'training_or_calibration':False,'purpose':'numerical diagnostic, not replacement VAE inference','gating':'No posterior comparison claims until every case passes convergence criteria.'}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    arr,lp,div=sample(y.numpy(),mu,A,out,a.warmup,a.draws,step_scale=a.step_scale)
    d=diagnose(arr,lp,div);(out/'convergence.json').write_text(json.dumps(d,indent=2))
    print('ALL_CONVERGED',d['all_passed'],flush=True)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest

if __name__=='__main__':main()

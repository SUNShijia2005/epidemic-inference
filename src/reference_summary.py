"""Summaries and convergence checks for joint_hmc.cpp output. Same criteria as joint_brownian_reference.py."""
import json
from pathlib import Path
import numpy as np
from brownian_mcmc import diagnostics

def load(path):
    x=np.fromfile(path,dtype=np.float32)
    return x.reshape(4,-1,122)

def summarize(folder,i):
    folder=Path(folder);s=load(folder/f'{i:04d}.bin').astype(np.float64);z=s[:,:,:121]
    info=json.loads((folder/f'{i:04d}.json').read_text())
    lb=np.log(.35)+.25*z[:,:,:1]+np.concatenate([np.zeros_like(z[:,:,:1]),.05*np.cumsum(z[:,:,1:120],axis=-1)],axis=-1)
    la=np.log(.2)+.2*z[:,:,120:121]
    r,b,t=diagnostics(np.concatenate([z,lb,lb-la,s[:,:,121:]],axis=-1))
    row={'case':i,'max_rhat':float(r.max()),'min_bulk_ess':float(b.min()),'min_tail_ess':float(t.min()),**info}
    row['passed']=bool(row['max_rhat']<1.01 and row['min_bulk_ess']>=400 and row['min_tail_ess']>=400 and row['divergences']==0)
    a=np.exp(la).reshape(-1);beta=np.exp(lb).reshape(-1,120);q=[.05,.95]
    out={'alpha_mean':a.mean(),'alpha_var':a.var(),'alpha_lo90':np.quantile(a,.05),'alpha_hi90':np.quantile(a,.95),'log_alpha_mean':la.mean(),'log_alpha_sd':la.std(),
         'beta_mean':beta.mean(0),'beta_var':beta.var(0),'beta_lo90':np.quantile(beta,.05,axis=0),'beta_hi90':np.quantile(beta,.95,axis=0)}
    return row,out,a.astype(np.float32)

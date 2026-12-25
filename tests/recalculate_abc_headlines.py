"""Independent recomputation of the headline numbers from the raw draws. Shares no code with abc_tools or abc_study.
usage: python tests/recalculate_abc_headlines.py hmc S_h1.5 F_h0.5 hmc_totals S_h1"""
import json, os, sys
import numpy as np
OUT, HM = 'results_brownian/abc_mcmc_20261225/', 'results_brownian/rk4_vae_20261224/hmc/'
RAW, HMC = os.environ.get('ABC_RAW', os.path.expanduser('~/abc_raw')), os.environ.get('HMC_RAW', '/tmp/rk4hmc/out')
t=np.load(HM+'truth_for_evaluation.npz'); A,B=t['alpha'].astype(np.float64),t['beta'].astype(np.float64); Rt=B/A[:,None]; res=json.load(open(OUT+'results.json'))
def raw(kind,i):
    if kind=='hmc': return np.fromfile(f'{HMC}/{i:04d}.bin','<f4').reshape(6000,122)[:,:121]
    if kind=='hmc_totals':
        g=f'{RAW}/formal/hmc_totals_rerun/{i:04d}.bin'; return np.fromfile(g if os.path.exists(g) else f'{RAW}/formal/hmc_totals/{i:04d}.bin','<f4').reshape(-1,122)[:,:121]
    return np.fromfile(f'{RAW}/formal/{kind}/{i:04d}.bin','<f4').reshape(4000,-1)[:,:121]
worst=0
for kind in sys.argv[1:]:
    acc={k:[] for k in ('a','b','r')}; cov={k:[] for k in ('a','b','r')}; la=[]; lv=[]
    for i in range(256):
        z=raw(kind,i).astype(np.float64); alpha=0.2*np.exp(0.2*z[:,120]); x=np.empty((len(z),120)); x[:,0]=np.log(0.35)+0.25*z[:,0]
        for d in range(1,120): x[:,d]=x[:,d-1]+0.05*z[:,d]
        beta=np.exp(x); r=beta/alpha[:,None]
        for k,v,tr in (('a',alpha[:,None],A[i:i+1]),('b',beta,B[i]),('r',r,Rt[i])):
            lo,hi=np.percentile(v,[5,95],axis=0); acc[k].append(np.mean((v.mean(0)-tr)**2)); cov[k].append(np.mean((tr>=lo)&(tr<=hi)))
        la.append(np.log(alpha).mean()); lv.append(np.log(alpha).var())
    la=np.array(la); T=np.log(A); slope=np.polyfit(T,la,1)[0]; back=np.polyfit(la,T,1)[0]; S=res['scores'][kind]
    mine={'alpha_rmse':np.sqrt(np.mean(acc['a'])),'beta_rmse':np.sqrt(np.mean(acc['b'])),'R_rmse':np.sqrt(np.mean(acc['r'])),'alpha_cov90':np.mean(cov['a']),'beta_cov90':np.mean(cov['b']),'R_cov90':np.mean(cov['r']),'loga_slope':slope,'loga_calib_slope':back,'loga_sd_ratio':np.sqrt(np.mean(lv)/.04)}
    for q,v in mine.items(): d=abs(v-S[q]['value']); worst=max(worst,d/abs(v)); print(f"{kind:12s} {q:18s} independent {v:.5f}  reported {S[q]['value']:.5f}  {'ok' if d<2e-3*max(1,abs(v)) else 'DIFFERENT'}")
print('largest relative difference',worst)

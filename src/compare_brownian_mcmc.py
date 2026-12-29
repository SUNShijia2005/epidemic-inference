"""20 preselected synthetic cases, four independent HMC chains per case.
Truth is saved separately and only read after convergence diagnostics are saved.
"""
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import brownian_beta_vae as B
import brownian_precision_vae as P
from brownian_mcmc import sample,diagnostics
OUT=Path('results_brownian/mcmc/reference')

def summarize():
    saved=np.load(OUT/'samples.npz');w=saved['w'].astype(float);lp=saved['logp']
    logbeta=B.LOG_INITIAL+.25*w[...,:1]+np.concatenate([np.zeros_like(w[...,:1]),.05*w[...,1:].cumsum(-1)],axis=-1)
    records=[]
    for i in range(20):
        # Diagnose every rate, every whitened coordinate, and target log density.
        monitored=np.concatenate([logbeta[:,:,i],w[:,:,i],lp[:,:,i,None]],-1)
        r,e,t=diagnostics(monitored)
        rec={'case':i+1,'max_rank_split_rhat':float(r.max()),'min_bulk_ess':float(e.min()),'min_tail_ess':float(t.min()),
            'divergences':int(saved['divergences'].reshape(4,20)[:,i].sum()),
            'acceptance':float(saved['acceptance'].reshape(4,20)[:,i].mean())}
        rec['passed']=bool(np.isfinite(r).all() and r.max()<1.01 and e.min()>=400 and t.min()>=400 and rec['divergences']==0)
        records.append(rec)
    (OUT/'diagnostics.json').write_text(json.dumps(records,indent=2))
    print(json.dumps(records,indent=2),flush=True)
    # No truth access above this point. Evaluate only AFTER diagnostic gate.
    truth=np.load(OUT/'evaluation_truth.npz')['beta']
    obs=np.load(OUT/'observations.npy')
    model=P.Model();model.load_state_dict(torch.load('results_brownian/precision/model.pt',weights_only=False)['model']);model.eval()
    vae=P.predict(model,obs)
    pooled=np.exp(logbeta).reshape(-1,20,120)
    mean=pooled.mean(0);lo,hi=np.quantile(pooled,[.05,.95],axis=0)
    logsd=logbeta.reshape(-1,20,120).std(0,ddof=1)
    vlm=(vae['beta_lo90'].log()+vae['beta_hi90'].log()).numpy()/2
    vsd=(vae['beta_hi90'].log()-vae['beta_lo90'].log()).numpy()/(2*1.644853627)
    mlm=logbeta.reshape(-1,20,120).mean(0)
    comparison=[]
    for i,r in enumerate(records):
        z={'case':i+1,'reference_passed':r['passed'],
            'vae_to_mcmc_log_sd_median':float(np.median(vsd[i]/logsd[i])),
            'mean_log_offset_in_mcmc_sd_rms':float(np.sqrt(np.mean(((vlm[i]-mlm[i])/logsd[i])**2))),
            'vae_coverage':float(np.mean((truth[i]>=vae['beta_lo90'][i].numpy())&(truth[i]<=vae['beta_hi90'][i].numpy()))),
            'mcmc_coverage':float(np.mean((truth[i]>=lo[i])&(truth[i]<=hi[i])))}
        # Lag correlation on log trajectories, pooled within-case posterior draws.
        draws=logbeta[:,:,i].reshape(-1,120)
        z['mcmc_mean_lag1_correlation']=float(np.mean([np.corrcoef(draws[:,j],draws[:,j+1])[0,1] for j in range(119)]))
        comparison.append(z)
    (OUT/'comparison.json').write_text(json.dumps(comparison,indent=2))
    np.savez_compressed(OUT/'summary.npz',mcmc_mean=mean,mcmc_lo90=lo,mcmc_hi90=hi,truth=truth,**{k:v.numpy() for k,v in vae.items()})
    passed=[r['case'] for r in records if r['passed']]
    # Fixed first six, show diagnostic status rather than choosing good results.
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for i,ax in enumerate(axes.flat):
        ax.plot(truth[i],color='black',label='Truth (evaluation only)');ax.plot(vae['beta_mean'][i],color='tab:orange',label='VAE')
        ax.fill_between(np.arange(120),vae['beta_lo90'][i],vae['beta_hi90'][i],color='tab:orange',alpha=.15)
        ax.plot(mean[i],color='tab:blue',label='MCMC');ax.fill_between(np.arange(120),lo[i],hi[i],color='tab:blue',alpha=.2)
        ax.set(title=f"Case {i+1}: {'PASS' if records[i]['passed'] else 'NOT CONVERGED'}",xlabel='Day',ylabel='Beta')
    axes.flat[0].legend(fontsize=7);fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
    rows='\n'.join(f"|{r['case']}|{r['max_rank_split_rhat']:.4f}|{r['min_bulk_ess']:.0f}|{r['min_tail_ess']:.0f}|{r['passed']}|" for r in records)
    eligible=[c for c in comparison if c['reference_passed']]
    conclusions={'passed_cases':passed,'n_passed':len(passed),'n_total':20}
    if eligible:
        conclusions.update({'median_vae_to_mcmc_log_sd':float(np.median([c['vae_to_mcmc_log_sd_median'] for c in eligible])),
            'median_standardized_mean_offset':float(np.median([c['mean_log_offset_in_mcmc_sd_rms'] for c in eligible])),
            'vae_coverage_passed_only':float(np.mean([c['vae_coverage'] for c in eligible])),
            'mcmc_coverage_passed_only':float(np.mean([c['mcmc_coverage'] for c in eligible]))})
    (OUT/'conclusions.json').write_text(json.dumps(conclusions,indent=2));print('CONCLUSIONS',conclusions,flush=True)
    (OUT/'REPORT.md').write_text(f'''# Brownian β: MCMC reference from the cases alone

20 simulated case series (seed 107001) were fixed in advance, not picked by how well they are estimated. Each has 4 independent HMC chains with 1000 warmup and 2000 kept draws per chain. The number of leapfrog steps is random between 10 and 30, and the step size is adapted during warmup only. A fixed linear preconditioner comes from the existing uncalibrated VAE, with initial offsets of scale 1, 2, 4, 8; it only helps the computation and does not change the target distribution. The target is always the negative binomial likelihood of the cases times the standard normal prior of the Brownian increments. The true β was stored separately and used for evaluation only after the diagnosis had been written to disk; no calibrator was read.

C++ likelihood differences and analytic gradients were checked element by element against automatic differentiation of the original PyTorch decoder. The same two Euler substeps per day are used; the numerical error relative to continuous time is not examined in this round.

Checked: all 120 values of log β, the 120 standardized increments, and the log posterior. Limits: rank-normalized folded split Rhat <1.01, bulk ESS and tail ESS both ≥400, and 0 events with an absolute energy error >1000 during sampling. Passing is not a mathematical proof of convergence; runs that fail cannot serve as a reliable reference.

|Outbreak|Largest Rhat|Smallest bulk ESS|Smallest tail ESS|Passed|
|---|---:|---:|---:|---|
{rows}

Outbreaks that passed: {passed}. comparison.json contains the log ratio of the VAE/MCMC standard deviations, the mean differences, and the correlations for each outbreak. Descriptive summary of the outbreaks that passed:

```json
{json.dumps(conclusions,indent=2)}
```

20 curves serve only to locate the problem and do not establish the overall coverage; the coverage within the subset that passed is also affected by the convergence filter. The figure always shows the first 6 outbreaks and marks those that did not converge. This round neither changed the VAE nor widened intervals with the truth.

Reference for the diagnostics: [Vehtari et al., rank normalization / folding / ESS](https://avehtari.github.io/rhat_ess/rhat_ess.html).
''')


def main():
    if OUT.exists():raise FileExistsError(OUT)
    OUT.mkdir(parents=True);torch.set_num_threads(1)
    data=B.simulate(20,107001)
    np.save(OUT/'observations.npy',data['y'].numpy());np.savez_compressed(OUT/'evaluation_truth.npz',beta=data['beta'].numpy())
    del data
    protocol={'case_seed':107001,'cases':20,'chains':4,'warmup':1000,'draws':2000,'seed':107,
        'target':'NB observation likelihood times standard normal Brownian increments',
        'truth_for_sampling':False,'calibration_used':False,'preconditioner':'frozen uncalibrated VAE precision',
        'diagnostics':'all log-beta, w and log target; rank folded split Rhat<1.01, bulk/tail ESS>=400, zero divergences'}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    y=np.load(OUT/'observations.npy');model=P.Model();model.load_state_dict(torch.load('results_brownian/precision/model.pt',weights_only=False)['model']);model.eval()
    with torch.no_grad():
        mu,L=model(torch.tensor(y));A=torch.linalg.solve_triangular(L.transpose(-1,-2),torch.eye(120).expand(20,-1,-1),upper=True)
    sample(y,mu.numpy().astype(float),A.numpy().astype(float),OUT,seed=107)
    summarize()

if __name__=='__main__':main()

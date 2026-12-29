"""Post-hoc reference comparison only. Does not read beta truth or calibrators."""
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import brownian_beta_vae as B
from refine_brownian_posterior import OUT,OBS,Local,score
REF=Path('results_brownian/mcmc/reference')

def main():
    torch.set_num_threads(1)
    gate=json.loads((REF/'diagnostics.json').read_text())
    accepted=np.array([r['passed'] for r in gate]);y=np.load(OBS)
    w=np.load(REF/'samples.npz')['w'].astype(float)
    logs=B.LOG_INITIAL+.25*w[...,:1]+np.concatenate([np.zeros_like(w[...,:1]),.05*w[...,1:].cumsum(-1)],-1)
    logs=logs.reshape(-1,20,120);mm=logs.mean(0);ms=logs.std(0,ddof=1)
    A=torch.tril(torch.ones(120,120,dtype=torch.float64))*.05;A[:,0]=.25
    result={};predictions={};details={}
    for name in ['initial','mean_only','mean_and_precision']:
        ck=torch.load(OUT/(name+'.pt'),weights_only=False)
        local=Local(ck['mu'],ck['U']);local.eval()
        with torch.no_grad():
            mu,L=local();cov=A@torch.cholesky_inverse(L)@A.T
            lm=B.log_path(mu).numpy();sd=cov.diagonal(dim1=-2,dim2=-1).sqrt().numpy()
            # Independent MC stream, unused in optimization or checkpoint selection.
            val,se=score(local,y,seed=111004)
        mass=(np.abs(logs-lm)<=1.644853627*sd).mean(0)
        center=((lm-mm)/ms)**2
        percase=[]
        for i in range(20):
            percase.append({'case':i+1,'reference_passed':bool(accepted[i]),'posterior_mass':float(mass[i].mean()),
                'center_rms_in_reference_sd':float(np.sqrt(center[i].mean())),
                'median_log_sd_ratio':float(np.median(sd[i]/ms[i])),
                'negative_elbo':val[i].item(),'negative_elbo_mc_se':se[i].item(),
                'selected_step':int(ck.get('chosen_step',torch.zeros(20))[i])})
        corrs={}
        for lag in [1,7,30]:
            localcorr=np.diagonal(cov.numpy(),offset=lag,axis1=-2,axis2=-1)/(sd[:,:-lag]*sd[:,lag:])
            z=logs-mm
            mcorr=(z[:,:,:-lag]*z[:,:,lag:]).sum(0)/(len(logs)-1)/(ms[:,:-lag]*ms[:,lag:])
            corrs[str(lag)]=float(np.abs(localcorr[accepted]-mcorr[accepted]).mean())
        result[name]={'reference_posterior_mass':float(mass[accepted].mean()),
            'mass_by_30days':[float(mass[accepted,i:i+30].mean()) for i in range(0,120,30)],
            'center_rms_in_reference_sd':float(np.sqrt(center[accepted].mean())),
            'median_log_sd_ratio':float(np.median((sd/ms)[accepted])),
            'mean_negative_elbo':val[accepted].mean().item(),
            'correlation_mean_abs_difference':corrs,
            'cases_mass_below_85pct':sum(c['posterior_mass']<.85 for c in percase if c['reference_passed'])}
        details[name]=percase
        predictions[name]={'mean':np.exp(lm+.5*sd**2),'lo':np.exp(lm-1.644853627*sd),'hi':np.exp(lm+1.644853627*sd),'logmean':lm,'logsd':sd}
    (OUT/'comparison.json').write_text(json.dumps(result,indent=2));(OUT/'per_case.json').write_text(json.dumps(details,indent=2))
    print(json.dumps(result,indent=2),flush=True)
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    refmean=np.exp(logs).mean(0);refl,refr=np.exp(np.quantile(logs,[.05,.95],axis=0))
    for i,ax in enumerate(axes.flat):
        ax.plot(refmean[i],color='black',label='MCMC reference');ax.fill_between(np.arange(120),refl[i],refr[i],color='grey',alpha=.18)
        ax.plot(predictions['initial']['mean'][i],color='tab:orange',ls='--',label='Encoder only')
        p=predictions['mean_and_precision'];ax.plot(p['mean'][i],color='tab:blue',label='Local observation ELBO')
        ax.fill_between(np.arange(120),p['lo'][i],p['hi'][i],alpha=.18)
        ax.set(title=f'Case {i+1}',xlabel='Day',ylabel='Beta')
    axes.flat[0].legend(fontsize=7);fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
    np.savez_compressed(OUT/'predictions.npz',**{name+'_'+k:v for name,p in predictions.items() for k,v in p.items()})
    rows='\n'.join(f"|{name}|{r['mean_negative_elbo']:.3f}|{r['reference_posterior_mass']:.2%}|{r['center_rms_in_reference_sd']:.3f}|{r['median_log_sd_ratio']:.3f}|" for name,r in result.items())
    (OUT/'REPORT.md').write_text(f'''# ELBO optimization for each outbreak with the same posterior form

The 20 existing case series are fixed; neither the true β nor a calibrator is read. The objective consists only of the negative binomial likelihood of the cases and the standard normal prior of the Brownian increments. The MCMC draws are used for comparison only after all optimization is finished; they are neither a teacher nor a criterion for model choice.

Compared: the original encoder; optimization of the posterior mean only; optimization of the mean and the rank-24 precision matrix together. The distribution is always N(mu,(I+UUᵀ)^(-1)) with 24 columns in U, so the posterior family is not more expressive. Each outbreak has its own parameters, with no shared training parameters. Both arms run 1500 steps with 32 antithetic draws per step; the mean is preconditioned with the initial posterior scale, and the objective is still the ordinary ELBO.

For each outbreak, the result is chosen among steps 0/500/1000/1500 by the ELBO of the observations only, scored with an independent Monte Carlo stream. The final report uses another stream of draws that took no part in the choice. The likelihood values and the custom backward gradient were both checked against the original PyTorch model. All 20 MCMC references pass the convergence checks set in advance.

|Method|Mean negative ELBO↓|Reference posterior probability inside the interval|Center deviation/reference standard deviation (RMS)↓|Log ratio of standard deviations (median)|
|---|---:|---:|---:|---:|
{rows}

The probability here is the share of MCMC reference draws inside the interval, not the coverage of the true β; the true β was not read. The figure always shows the first 6 outbreaks: black for MCMC, orange for the original encoder, blue for joint local optimization. For results by period, correlation over time, and each outbreak, see comparison.json and per_case.json.

Local optimization needs extra iterations for every new outbreak, so it does not mean that inference with one pass of the encoder has improved. This round proves neither a global optimum nor overall calibration, and it is not an independent test on new cases. If the same posterior form comes closer to the reference after local optimization, this supports a remaining gap in the amortized inference of the encoder; what is left may still come from optimization error, the restricted posterior form, and Monte Carlo error.\n''')

if __name__=='__main__':main()

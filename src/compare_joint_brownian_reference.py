"""Compare frozen VAE with converged same-model reference; no model fitting."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from scipy.stats import skew
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import brownian_joint_curved as J


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='results_brownian/joint_reference_20261012');a=ap.parse_args();root=Path(a.root)
    convergence=json.loads((root/'convergence.json').read_text())
    if not convergence['all_passed']:raise RuntimeError('Reference convergence gate failed; do not report this as a trustworthy posterior')
    protocol=json.loads((root/'protocol.json').read_text());path=Path(protocol['source_checkpoint'])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==protocol['checkpoint_sha256']
    samples=np.load(root/'samples.npz');w=samples['w'];truth=np.load(root/'truth_for_later_evaluation.npz');q=np.load(root/'vae_predictions.npz')
    torch.set_num_threads(1);m=J.Model();m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval()
    with torch.no_grad():
        mu,L,k=m(torch.tensor(np.load(root/'observations.npy')));cov=torch.cholesky_inverse(L)
    q_lm=J.ALPHA_M+J.ALPHA_S*mu[:,120].numpy();q_ls=J.ALPHA_S*np.sqrt(cov[:,120,120].numpy())
    ref={key:[] for key in q.files};logmeans=[];logsds=[];skews=[];correlations=[];ratiosds=[];examples=[]
    for i in range(w.shape[2]):
        z=w[:,:,i].reshape(-1,121).astype(np.float64)
        la=J.ALPHA_M+J.ALPHA_S*z[:,120];aa=np.exp(la)
        lb=np.log(.35)+.25*z[:,:1]+np.concatenate([np.zeros_like(z[:,:1]),.05*z[:,1:120].cumsum(1)],axis=1)
        bb=np.exp(lb)
        for par,values in [('alpha',aa),('beta',bb)]:
            ref[par+'_mean'].append(values.mean(0));lo,hi=np.quantile(values,[.05,.95],axis=0)
            ref[par+'_lo90'].append(lo);ref[par+'_hi90'].append(hi)
        corr=((lb-lb.mean(0))*(la-la.mean())[:,None]).mean(0)/(lb.std(0)*la.std())
        ref['beta_alpha_log_correlation'].append(corr);correlations.append(corr)
        logmeans.append(la.mean());logsds.append(la.std());skews.append(skew(la));ratiosds.append((lb-la[:,None]).std(0))
        if i<3:examples.append((aa.copy(),bb[:,60].copy()))
    ref={key:np.asarray(value) for key,value in ref.items()};lm=np.array(logmeans);ls=np.array(logsds)
    def performance(p):
        out={}
        for par in ['alpha','beta']:
            t=truth[par];out[par]={'rmse':float(np.sqrt(np.mean((p[par+'_mean']-t)**2))),'coverage90':float(((t>=p[par+'_lo90'])&(t<=p[par+'_hi90'])).mean()),'mean_width90':float((p[par+'_hi90']-p[par+'_lo90']).mean())}
        return out
    alpha_width_ratio=(q['alpha_hi90']-q['alpha_lo90'])/(ref['alpha_hi90']-ref['alpha_lo90'])
    beta_width_ratio=(q['beta_hi90']-q['beta_lo90'])/(ref['beta_hi90']-ref['beta_lo90'])
    center=(q_lm-lm)/ls
    results={'n_cases':len(lm),'vae':performance(q),'reference':performance(ref),'reference_quality':{'max_rhat':max(c['max_rhat'] for c in convergence['cases']),'min_bulk_ess':min(c['min_bulk_ess'] for c in convergence['cases']),'min_tail_ess':min(c['min_tail_ess'] for c in convergence['cases'])},'alpha':{'median_vae_to_reference_width_ratio':float(np.median(alpha_width_ratio)),'width_ratio_range':[float(alpha_width_ratio.min()),float(alpha_width_ratio.max())],'cases_vae_narrower':int((alpha_width_ratio<1).sum()),'log_center_error_rms_reference_sd':float(np.sqrt(np.mean(center**2))),'median_reference_log_sd_over_prior_log_sd':float(np.median(ls/J.ALPHA_S)),'median_abs_reference_log_skewness':float(np.median(np.abs(skews))),'median_abs_beta_alpha_log_correlation':float(np.median(np.abs(correlations)))},'beta':{'median_vae_to_reference_pointwise_width_ratio':float(np.median(beta_width_ratio))},'per_case':{'alpha_width_ratio':alpha_width_ratio.tolist(),'alpha_log_center_error_reference_sd':center.tolist(),'reference_alpha_log_sd_over_prior_sd':(ls/J.ALPHA_S).tolist(),'reference_alpha_log_skewness':np.array(skews).tolist()},'limitations':'32 diagnostic epidemics, not a new population coverage benchmark. MCMC is convergence-checked numerical evidence, not exact analytic posterior. VAE and reference use identical 2-step decoder, so comparison isolates inference rather than numerical-integrator mismatch. No training/calibration/deployment changes.'}
    (root/'comparison.json').write_text(json.dumps(results,indent=2));np.savez_compressed(root/'reference_predictions.npz',**ref)
    fig,axs=plt.subplots(1,3,figsize=(14,4.8));fig.subplots_adjust(top=.78,bottom=.22,wspace=.3)
    for i,(aa,bb) in enumerate(examples):
        ax=axs[i];ax.hist(aa,bins=45,density=True,color='#168b97',alpha=.45,label='Same-model HMC')
        x=np.linspace(min(aa.min(),q['alpha_lo90'][i])*.97,max(aa.max(),q['alpha_hi90'][i])*1.03,400)
        density=np.exp(-.5*((np.log(x)-q_lm[i])/q_ls[i])**2)/(x*q_ls[i]*np.sqrt(2*np.pi))
        ax.plot(x,density,color='#b85c1b',lw=2,label='Frozen VAE')
        ax.axvline(truth['alpha'][i],color='black',ls=':',label='Generating alpha')
        ax.set(title=f'Fixed diagnostic case {i+1}',xlabel='Recovery rate alpha',ylabel='Posterior density');ax.spines[['top','right']].set_visible(False)
    axs[0].legend(fontsize=9);fig.suptitle('Unknown alpha with time-varying beta: same-model posterior check',fontsize=17,weight='bold')
    fig.text(.5,.065,'First three cases, without selection. HMC and VAE use identical observations, priors and SIR likelihood.',ha='center',fontsize=10)
    fig.text(.5,.025,'Numerical reference is for diagnosis only; no reference samples or parameter truths are used to train or calibrate the VAE.',ha='center',fontsize=10)
    fig.savefig(root/'alpha_posterior_comparison.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.7));fig.subplots_adjust(bottom=.2,top=.8)
    axs[0].scatter(np.arange(1,len(lm)+1),alpha_width_ratio,color='#168b97');axs[0].axhline(1,ls='--',color='black');axs[0].set(xlabel='Diagnostic case',ylabel='VAE / reference interval width',title='Alpha 90% interval width')
    axs[1].scatter(np.arange(1,len(lm)+1),center,color='#168b97');axs[1].axhline(0,ls='--',color='black');axs[1].set(xlabel='Diagnostic case',ylabel='Log-alpha center error / reference SD',title='Alpha posterior center')
    fig.suptitle('Diagnose uncertainty and center separately',fontsize=17,weight='bold');fig.text(.5,.055,'All 32 predetermined diagnostic cases; comparison does not change production predictions.',ha='center',fontsize=10)
    fig.savefig(root/'width_and_center.png',dpi=180);plt.close(fig)
    print(json.dumps({k:v for k,v in results.items() if k!='per_case'},indent=2),flush=True)

if __name__=='__main__':main()

"""Per-day split conformal intervals across independent simulated epidemics.
These are calibrated marginal coverage sets, NOT VAE posterior credible intervals.
"""
import hashlib,json,math
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import brownian_beta_vae as B
import brownian_precision_vae as P
OUT=Path('results_brownian/precision')

def log_stats(p):
    return (p['beta_hi90'].log()+p['beta_lo90'].log())/2,(p['beta_hi90'].log()-p['beta_lo90'].log())/(2*1.644853627)

def fit_quantiles(p,truth,level=.9):
    lm,sd=log_stats(p);scores=(truth.log()-lm).abs()/sd
    n=len(scores);k=math.ceil((n+1)*level)
    if k>n:return torch.full((120,),float('inf'))
    return scores.kthvalue(k,dim=0).values

def apply(p,q):
    lm,sd=log_stats(p)
    return {'beta_mean':p['beta_mean'],'beta_lo90':(lm-q*sd).exp(),'beta_hi90':(lm+q*sd).exp()}

def main():
    target=OUT/'calibration.json'
    if target.exists():raise FileExistsError(target)
    torch.set_num_threads(1);checkpoint=OUT/'model.pt'
    model=P.Model();model.load_state_dict(torch.load(checkpoint,weights_only=False)['model']);model.eval()
    cal=B.simulate(2048,96006);q=fit_quantiles(P.predict(model,cal['y']),cal['beta'])
    metadata={'method':'per-day split conformal, absolute standardized log error','nominal':.9,
        'calibration_seed':96006,'calibration_curves':2048,'order_statistic':math.ceil(2049*.9),
        'q':q.tolist(),'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'uses_simulated_beta_truth_for_calibration':True,'posterior_credible_interval':False,
        'guarantee_scope':'each fixed day, marginal across exchangeable epidemic curves; not simultaneous, not conditional per curve, not real-data guarantee'}
    target.write_text(json.dumps(metadata,indent=2))
    # Freeze calibration before generating the final test set.
    test=B.simulate(4096,96007);raw=P.predict(model,test['y']);corrected=apply(raw,q)
    predictions={'previous':B.predict(model.base,test['y']),'raw_precision':raw,'calibrated':corrected}
    results={};truth=test['beta'];rng=np.random.default_rng(96008);boot=rng.integers(0,len(truth),(500,len(truth)))
    for name,p in predictions.items():
        coverage=((truth>=p['beta_lo90'])&(truth<=p['beta_hi90'])).float()
        results[name]={'coverage90':coverage.mean().item(),'width90':(p['beta_hi90']-p['beta_lo90']).mean().item(),
            'rmse':(truth-p['beta_mean']).square().mean().sqrt().item(),
            'coverage95_ci':np.quantile(coverage.mean(1).numpy()[boot].mean(1),[.025,.975]).tolist(),
            'coverage_by_30days':[coverage[:,i:i+30].mean().item() for i in range(0,120,30)],
            'coverage_by_day':coverage.mean(0).tolist()}
    (OUT/'calibration_test.json').write_text(json.dumps({'test_seed':96007,'curves':4096,'results':results},indent=2))
    np.savez_compressed(OUT/'calibrated_examples.npz',truth=truth[:6].numpy(),y=test['y'][:6].numpy(),
        raw_lo=raw['beta_lo90'][:6].numpy(),raw_hi=raw['beta_hi90'][:6].numpy(),**{k:v[:6].numpy() for k,v in corrected.items()})
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for name,r in results.items():axes[0].plot(r['coverage_by_day'],label=name)
    axes[0].axhline(.9,color='black',ls='--');axes[0].set(xlabel='Day',ylabel='Coverage',ylim=(.4,1),title='Frozen calibration: 4096 new curves');axes[0].legend()
    axes[1].plot(q.numpy()/1.644853627);axes[1].axhline(1,color='black',ls='--');axes[1].set(xlabel='Day',ylabel='Log interval half-width multiplier',title='Learned from separate calibration set')
    fig.tight_layout();fig.savefig(OUT/'calibration.png',dpi=160);plt.close(fig)
    print(json.dumps({k:{j:v for j,v in r.items() if j!='coverage_by_day'} for k,r in results.items()},indent=2),flush=True)
    rows='\n'.join(f"|{k}|{r['coverage90']:.2%}|{r['width90']:.5f}|{r['rmse']:.5f}|" for k,r in results.items())
    with (OUT/'REPORT.md').open('a') as f:f.write(f'''\n## Calibration on independent simulations: fixes the interval coverage, not the posterior\n\nAfter the model was frozen, the true simulated β of 2048 independent calibration curves (96006) is used. For each fixed day, the absolute standardized log errors are computed and the order statistic number ceil((2048+1)×0.9)=1845 is taken as q_t. The interval is exp(log center ± q_t×log standard deviation). Different days are not pooled as independent samples; the independent unit is the epidemic curve. The calibration factors were written to disk before the 4096 final test curves (96007) were generated.\n\n|Method|Daily 90% coverage|Mean width|β RMSE|\n|---|---:|---:|---:|\n{rows}\n\nThis is split conformal calibration by day. If calibration curves and new curves are exchangeable, it guarantees marginal coverage over curves for each fixed day. It guarantees neither simultaneous coverage of the whole path nor conditional coverage for a given case series, and results from the same simulation mechanism do not carry over directly to real data. The calibration openly uses the true simulated β; the training of the VAE still uses no β labels. The intervals are not posterior credible intervals, and neither the posterior distribution nor the point estimates were changed. The calibrator is tied to the given model by SHA256 and cannot be reused for another model.\n\nReference for the method: [Angelopoulos & Bates, A Gentle Introduction to Conformal Prediction](https://arxiv.org/abs/2107.07511).\n''')

if __name__=='__main__':main()

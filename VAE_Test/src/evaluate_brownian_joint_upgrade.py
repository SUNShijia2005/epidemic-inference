"""Final paired test after checkpoint selection. Never updates model weights."""
import hashlib,json,time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import brownian_joint_flexible as J
import brownian_joint_coupled as C
import brownian_joint_curved as F
from brownian_joint_elbo import objective as gaussian_objective

@torch.no_grad()
def metrics(data,p,boot):
    out={}
    for parameter in ['alpha','beta']:
        truth=data[parameter];mean=p[parameter+'_mean'];lo=p[parameter+'_lo90'];hi=p[parameter+'_hi90']
        covered=((truth>=lo)&(truth<=hi)).float()
        per_case=covered.reshape(len(truth),-1).mean(1).numpy()
        score=hi-lo+20*(lo-truth).clamp_min(0)+20*(truth-hi).clamp_min(0)
        out[parameter]={'rmse':(truth-mean).square().mean().sqrt().item(),'coverage90':covered.mean().item(),
            'coverage95_ci':np.quantile(per_case[boot].mean(1),[.025,.975]).tolist(),
            'mean_interval_width':(hi-lo).mean().item(),'interval_score90':score.mean().item()}
        if parameter=='alpha':out[parameter]['correlation']=float(np.corrcoef(truth,mean)[0,1])
        else:out[parameter]['coverage_by_30days']=[covered[:,i:i+30].mean().item() for i in range(0,120,30)]
    return out

@torch.no_grad()
def score(model,backend,y):
    objective=F.objective if backend is F else gaussian_objective
    with torch.random.fork_rng():
        torch.manual_seed(210003)
        return sum(objective(model,b,256).item()*len(b) for b in y.split(16))/len(y)

def main():
    torch.set_num_threads(1)
    out=Path('results_brownian/joint_alpha_upgrade')
    out.mkdir(exist_ok=False)
    arms={'previous':(C,Path('results_brownian/joint_alpha_coupled/model.pt')),
          'flexible':(J,Path('results_brownian/joint_alpha_flexible/model.pt')),
          'curved':(F,Path('results_brownian/joint_alpha_curved/model.pt'))}
    models={};scores={};digests={}
    yv=J.simulate(512,210001)['y']
    for name,(backend,path) in arms.items():
        if name!='previous':
            sel=json.loads((path.parent/'selection.json').read_text())
            assert sel['test_generated'] is False
            assert hashlib.sha256(path.read_bytes()).hexdigest()==sel['checkpoint_sha256']
        ck=torch.load(path,weights_only=False);m=backend.Model();m.load_state_dict(ck['model']);m.eval()
        models[name]=m;scores[name]=score(m,backend,yv)
        digests[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    winner=min(scores,key=scores.get)
    print('Validation-only selection:',scores,winner,flush=True)
    # Check numerical quadrature on counts-only validation before any test data.
    numerical={}
    small=yv[:16]
    p128=F.predict(models['curved'],small,quadrature=128)
    p256=F.predict(models['curved'],small,quadrature=256)
    numerical['max_interval_relative_difference_128_vs_256']=max(float(((p128[k]-p256[k]).abs()/p256[k].clamp_min(1e-8)).max()) for k in ['beta_lo90','beta_hi90'])
    selection={'validation_scores_256_draws':scores,'validation_seed':210001,'mc_seed':210003,
        'winner':winner,'checkpoint':str(arms[winner][1]),'checkpoint_sha256':digests,
        'test_generated':False,'test_seed':220001,'test_size':2048,'numerical_validation':numerical}
    (out/'selection.json').write_text(json.dumps(selection,indent=2))
    # Weights and model choice now frozen. Test truths only enter metrics below.
    data=J.simulate(2048,220001)
    rng=np.random.default_rng(220002);boot=rng.integers(0,len(data['y']),(1000,len(data['y'])))
    results={};predictions={}
    for name,(backend,path) in arms.items():
        t=time.perf_counter()
        p=backend.predict(models[name],data['y'],quadrature=256) if backend is F else backend.predict(models[name],data['y'])
        results[name]=metrics(data,p,boot);results[name]['prediction_seconds']=time.perf_counter()-t;predictions[name]=p
        np.savez_compressed(out/(name+'_predictions.npz'),**{k:v.numpy() for k,v in p.items()})
        print(name,results[name],flush=True)
    results['alpha_prior_mean_rmse']=(data['alpha']-np.exp(J.ALPHA_M+.5*J.ALPHA_S**2)).square().mean().sqrt().item()
    (out/'metrics.json').write_text(json.dumps(results,indent=2))
    np.savez_compressed(out/'test_data.npz',**{k:v.numpy() for k,v in data.items()})
    selection['test_generated']=True
    (out/'evaluation_record.json').write_text(json.dumps(selection,indent=2))
    fig,axes=plt.subplots(2,3,figsize=(13,8));a=data['alpha'].numpy()
    for ax,name in zip(axes[0,:2],['previous',winner]):
        ax.scatter(a,predictions[name]['alpha_mean'],s=5,alpha=.2)
        ax.plot([a.min(),a.max()],[a.min(),a.max()],'k--')
        ax.set(xlabel='True recovery rate alpha',ylabel='Posterior mean',title=name)
    axes[0,2].plot(data['y'][0]);axes[0,2].set(title='First held-out epidemic',xlabel='Day',ylabel='Reported cases')
    for i,ax in enumerate(axes[1]):
        p=predictions[winner];ax.plot(data['beta'][i],color='black',label='Truth')
        ax.plot(predictions['previous']['beta_mean'][i],ls='--',color='tab:orange',label='Previous')
        ax.plot(p['beta_mean'][i],color='tab:blue',label=winner)
        ax.fill_between(np.arange(120),p['beta_lo90'][i],p['beta_hi90'][i],alpha=.2)
        ax.set(title=f'Fixed test example {i+1}',xlabel='Day',ylabel='Beta')
    axes[1,0].legend();fig.tight_layout();fig.savefig(out/'comparison.png',dpi=160);plt.close(fig)
    rows=[]
    for name in arms:
        for parameter in ['alpha','beta']:
            r=results[name][parameter]
            rows.append(f"|{name}|{parameter}|{r['rmse']:.5f}|{r['coverage90']:.2%}|{r['mean_interval_width']:.5f}|{r['interval_score90']:.5f}|")
    report="""# Unknown α and β(t): improving the VAE without true parameter values

α is the unknown recovery rate, constant within each outbreak. β(t) is a 120-day path whose logarithm is a Brownian motion. There is no temperature input. Fixed as before: rho=0.1, negative binomial k=10, population 100000, I0=20, daily step of log-beta 0.05. The model therefore does not estimate all epidemic parameters at once.

## What changed

flexible: adds an encoder that reads the whole case series and learns the posterior mean, the diagonal precision, and the direction of the alpha-beta correlation. The base precision is relaxed from I+UUᵀ to diag(d(y))+UUᵀ, still a joint Gaussian.

curved: also adds a centered quadratic shear from alpha to beta, which expresses curved relations between the parameters. The Jacobian determinant of the transformation is 1, so the KL is still computed exactly. The SIR decoder, the priors, the ELBO weights, and the interval quantiles did not change.

## Separation of information and model selection

The encoder reads case counts only. Training and validation use only the likelihood of the cases and the priors fixed in advance. They never read the true alpha/beta, the hidden number of infections, the noise-free mean of the cases, an MCMC teacher, or calibration results. The input scaling comes from the earlier training cases, and the earlier weights were also trained with the ELBO of the cases. Predictions use the complete 120-day series, so this is retrospective smoothing, not online filtering.

Both candidates were trained for 160 epochs with 2048 new simulated case series per epoch (seeds 200000–200159). The weights of each were chosen on the same validation set, 210001, with the validation ELBO from 64 draws. The original model and the two candidates were then compared with the validation ELBO from 256 draws. The 2048 new test outbreaks, 220001, were generated only after the hash of the weights and the selection had been locked. Only this evaluation script uses the true parameters, for scores and figures; they were not used to train, to adjust intervals, or to select a model.

## Results on the same new test set

|Model|Parameter|RMSE↓|90% interval coverage|Mean width|90% interval score↓|
|---|---|---:|---:|---:|---:|
"""+'\n'.join(rows)+f"""

Validation negative ELBO (lower is better): {scores}. Selected: {winner}.

The interval score penalizes both intervals that are too wide and intervals that miss the truth. The beta coverage is marginal coverage by day, not simultaneous coverage of the whole path. The 95% bootstrap intervals of the coverage resample whole outbreaks; see metrics.json. The figure always shows the first 3 beta paths.

The mean of the curved posterior has a closed form and its quantiles come from one-dimensional numerical integration. No SIR run and no optimization for individual outbreaks is needed. Differences between quadrature of order 128 and 256 on the validation set: {numerical}. The KL, the gradients, the Jacobian of the transformation, and the limit of zero curvature were all checked numerically.

One training seed only, and simulations from the same mechanism. The new network and the extra training act together, so the gain cannot be credited to the architecture alone. Coverage below 90% has to be reported as it is, and it does not represent the exact posterior or performance on real data.
"""
    (out/'REPORT.md').write_text(report)

if __name__=='__main__':main()

"""Freeze validation selection before paired independent test; no calibration."""
import json,time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import brownian_beta_vae as B
import brownian_temporal_vae as T
from continue_brownian_temporal import OUT,SEEDS,INITIAL
from brownian_fast_elbo import objective

def main():
    torch.set_num_threads(1)
    if (OUT/'metrics.json').exists():raise FileExistsError('Evaluation already exists')
    paths={'previous':Path(INITIAL)}
    scores={'previous':json.loads((OUT/f'seed{SEEDS[0]}'/'complete.json').read_text())['initial_validation']}
    for seed in SEEDS:
        dest=OUT/f'seed{seed}';done=json.loads((dest/'complete.json').read_text())
        paths[f'seed{seed}']=dest/'model.pt';scores[f'seed{seed}']=done['best_validation'];scores['previous']=done['initial_validation']
    training_scores=scores.copy();validation_y=B.simulate(1024,149001)['y']
    for name,path in paths.items():
        m=T.Model();m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval()
        with torch.no_grad(),torch.random.fork_rng():
            torch.manual_seed(149005)
            scores[name]=sum(objective(m,b,128).item()*len(b) for b in validation_y.split(32))/len(validation_y)
    winner=min(scores,key=scores.get)
    (OUT/'selection.json').write_text(json.dumps({'scores':scores,'training_scores_draws32':training_scores,'final_validation_draws':128,'winner':winner,'checkpoint':str(paths[winner]),
        'test_not_yet_generated':True,'criterion':'validation ELBO only'},indent=2))
    test=B.simulate(4096,149003);truth=test['beta'];rng=np.random.default_rng(149004)
    bootstrap=rng.integers(0,len(truth),(500,len(truth)))
    metrics={};preds={};curve_stats={}
    for name,path in paths.items():
        m=T.Model();m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval()
        before=time.perf_counter();p=T.predict(m,test['y']);elapsed=time.perf_counter()-before;preds[name]=p
        cover=((truth>=p['beta_lo90'])&(truth<=p['beta_hi90'])).float().numpy()
        error=(truth-p['beta_mean']).square().numpy();width=(p['beta_hi90']-p['beta_lo90']).numpy()
        lm=(p['beta_lo90'].log()+p['beta_hi90'].log()).numpy()/2
        logerror=(truth.log().numpy()-lm)**2
        metrics[name]={'beta_rmse':float(np.sqrt(error.mean())),'coverage90':float(cover.mean()),'width90':float(width.mean()),
            'coverage_ci95':np.quantile(cover.mean(1)[bootstrap].mean(1),[.025,.975]).tolist(),
            'late60_rmse':float(np.sqrt(error[:,60:].mean())),'late60_coverage90':float(cover[:,60:].mean()),
            'late60_width90':float(width[:,60:].mean()),'late60_log_center_rmse':float(np.sqrt(logerror[:,60:].mean())),
            'coverage_by_30days':[float(cover[:,i:i+30].mean()) for i in range(0,120,30)],
            'rmse_by_30days':[float(np.sqrt(error[:,i:i+30].mean())) for i in range(0,120,30)],'prediction_seconds_4096':elapsed}
        curve_stats[name]={'coverage':cover.mean(1),'late_coverage':cover[:,60:].mean(1),'late_mse':error[:,60:].mean(1)}
        np.savez_compressed(OUT/(name+'.npz'),**{k:v.numpy() for k,v in p.items()})
    improvements={}
    for name in list(paths)[1:]:
        entry={}
        for field in ['coverage','late_coverage','late_mse']:
            delta=curve_stats[name][field]-curve_stats['previous'][field]
            entry[field]={'difference':float(delta.mean()),'paired_curve_bootstrap_ci95':np.quantile(delta[bootstrap].mean(1),[.025,.975]).tolist()}
        improvements[name]=entry
    np.savez_compressed(OUT/'test_data.npz',**{k:v.numpy() for k,v in test.items()})
    (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2));(OUT/'paired_changes.json').write_text(json.dumps(improvements,indent=2))
    print(json.dumps({'winner':winner,'metrics':metrics,'paired_changes':improvements},indent=2),flush=True)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for name,p in preds.items():
        cover=((truth>=p['beta_lo90'])&(truth<=p['beta_hi90'])).float().mean(0)
        axes[0].plot(cover,label=name)
        err=(truth-p['beta_mean']).square().mean(0).sqrt();axes[1].plot(err,label=name)
    axes[0].axhline(.9,color='black',ls='--');axes[0].set(xlabel='Day',ylabel='Coverage',ylim=(.65,1))
    axes[1].set(xlabel='Day',ylabel='Beta RMSE');axes[0].legend();fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
    rows='\n'.join(f"|{name}|{v['beta_rmse']:.5f}|{v['coverage90']:.2%}|{v['late60_rmse']:.5f}|{v['late60_coverage90']:.2%}|{v['late60_width90']:.5f}|" for name,v in metrics.items())
    (OUT/'REPORT.md').write_text(f'''# Continued training of the current time-series VAE: three random seeds

The architecture, the Brownian prior, the fixed physical parameters, the rank-24 posterior, and the ordinary ELBO are unchanged. Training continues from the same current default weights with the three random seeds 151/157/163, 60 epochs each with 2048 newly simulated case series per epoch. The seed changes the simulated data, the permutations, and the Monte Carlo draws; this tests the randomness of continued training, not the stability of independent initializations from scratch. The learning rate is annealed from 0.0001 to 0.00001. Only the time-series encoder is updated.

Validation set of 1024 curves (149001); every arm includes the original model without continued training. Each arm first chooses its weights by the validation ELBO with 32 draws; the final ranking was checked on the same validation set with independent random streams and 128 draws (without the test set). Final validation negative ELBO: {scores}; selected: {winner}. The 4096 new test curves (149003) were generated only after the choice had been written to disk. The true β is used only in the test evaluation; there is no supervision by parameters, no MCMC teacher, no calibration on true values, and no optimization for individual outbreaks. Inference is still one forward pass.

|Model|RMSE, all days|90% coverage, all days|RMSE, last 60 days|Coverage, last 60 days|Interval width, last 60 days|
|---|---:|---:|---:|---:|---:|
{rows}

paired_changes.json gives intervals of the paired changes from a bootstrap over whole curves, so that the 120 days are not treated as independent samples. metrics.json contains the results for each block of 30 days and the errors of the log center. All models are compared on the same test set; the numbers must not be subtracted from those of the previous round on another test set. The results of these three seeds of continued training do not guarantee stability for every initialization or for real data.
''')

if __name__=='__main__':main()

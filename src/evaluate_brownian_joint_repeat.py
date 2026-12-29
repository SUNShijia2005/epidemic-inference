"""Frozen-checkpoint repeated-seed evaluation; no fitting or calibration."""
import hashlib,json,time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import brownian_joint_curved as J
import brownian_joint_coupled as C
from evaluate_brownian_joint_upgrade import metrics
OUT=Path('results_brownian/joint_alpha_repeat')

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def grouping(y,cutpoints):
    total=y.sum(1).numpy();peak=y.argmax(1).numpy()
    groups={'case_total':{name:mask for name,mask in zip(['low','middle','high'],[total<=cutpoints[0],(total>cutpoints[0])&(total<=cutpoints[1]),total>cutpoints[1]])},
            'peak_day':{f'{start+1}-{end}':(peak>=start)&(peak<end) for start,end in [(0,40),(40,80),(80,120)]}}
    return groups


def diagnostic(data,p,groups):
    a=data['alpha'].numpy();b=data['beta'].numpy()
    ac=((a>=p['alpha_lo90'].numpy())&(a<=p['alpha_hi90'].numpy()))
    bc=((b>=p['beta_lo90'].numpy())&(b<=p['beta_hi90'].numpy()))
    out={}
    for category,masks in groups.items():
        out[category]={}
        for label,mask in masks.items():
            n=int(mask.sum())
            out[category][label]={'n':n,'alpha_coverage90':float(ac[mask].mean()) if n else None,
                'beta_coverage90':float(bc[mask].mean()) if n else None,
                'alpha_rmse':float(np.sqrt(np.mean((a[mask]-p['alpha_mean'].numpy()[mask])**2))) if n else None,
                'beta_rmse':float(np.sqrt(np.mean((b[mask]-p['beta_mean'].numpy()[mask])**2))) if n else None}
    out['miss_direction']={'alpha_true_below_interval':float((a<p['alpha_lo90'].numpy()).mean()),'alpha_true_above_interval':float((a>p['alpha_hi90'].numpy()).mean()),'beta_true_below_interval':float((b<p['beta_lo90'].numpy()).mean()),'beta_true_above_interval':float((b>p['beta_hi90'].numpy()).mean())}
    return out


def main():
    torch.set_num_threads(1)
    if (OUT/'evaluation_lock.json').exists():raise FileExistsError('Evaluation already locked/run')
    protocol=json.loads((OUT/'protocol.json').read_text())
    assert digest(Path(protocol['warm_start']))==protocol['warm_start_sha256']
    arms={'previous':(C,Path(protocol['warm_start'])),
          'current':(J,Path('results_brownian/joint_alpha_curved/model.pt'))}
    arms.update({f'seed{s}':(J,OUT/f'seed{s}'/'model.pt') for s in protocol['seeds']})
    locks={}
    for name,(backend,path) in arms.items():
        if name.startswith('seed'):
            sel=json.loads((path.parent/'selection.json').read_text())
            assert not sel['test_generated']
            assert digest(path)==sel['checkpoint_sha256']
            ck=torch.load(path,weights_only=False)
            assert ck['protocol']['epochs']==160 and ck['protocol']['warm_start_sha256']==protocol['warm_start_sha256']
            locks[name]={'path':str(path),'sha256':digest(path),'selected_epoch':sel['epoch'],'validation_negative_elbo':sel['validation']}
        else:locks[name]={'path':str(path),'sha256':digest(path)}
    # Group thresholds are defined from validation counts, before generating the test.
    yv=J.simulate(512,protocol['validation_seed'])['y']
    cutpoints=np.quantile(yv.sum(1).numpy(),[1/3,2/3]).tolist()
    lock={'checkpoints':locks,'test_generated':False,'test_seed':protocol['test_seed'],
          'validation_case_total_tertiles':cutpoints,'selection':'all three repeats included, no test-based choice'}
    (OUT/'evaluation_lock.json').write_text(json.dumps(lock,indent=2))
    print('All checkpoints frozen; generating new test once.',flush=True)
    data=J.simulate(protocol['test_size'],protocol['test_seed'])
    masks=grouping(data['y'],cutpoints)
    a=data['alpha'].numpy()
    masks['true_alpha_evaluation_only']={'<0.16':a<.16,'0.16-0.20':(a>=.16)&(a<.20),'0.20-0.24':(a>=.20)&(a<.24),'>=0.24':a>=.24}
    rng=np.random.default_rng(340002);boot=rng.integers(0,len(a),(1000,len(a)))
    all_metrics={};diagnostics={};preds={}
    for name,(backend,path) in arms.items():
        assert digest(path)==locks[name]['sha256']
        ck=torch.load(path,weights_only=False);m=backend.Model();m.load_state_dict(ck['model']);m.eval()
        start=time.perf_counter();p=backend.predict(m,data['y']);preds[name]=p
        assert all(torch.isfinite(v).all() for v in p.values())
        for param in ['alpha','beta']:assert (p[param+'_lo90']<p[param+'_hi90']).all()
        all_metrics[name]=metrics(data,p,boot);all_metrics[name]['prediction_seconds']=time.perf_counter()-start
        diagnostics[name]=diagnostic(data,p,masks)
        np.savez_compressed(OUT/(name+'_predictions.npz'),**{k:v.numpy() for k,v in p.items()})
        print(name,all_metrics[name],flush=True)
    # Each paired difference uses the same epidemic and whole-epidemic bootstrap.
    paired={}
    for name in [f'seed{s}' for s in protocol['seeds']]:
        paired[name]={}
        for param in ['alpha','beta']:
            truth=data[param].numpy()
            def per_case(p):
                covered=((truth>=p[param+'_lo90'].numpy())&(truth<=p[param+'_hi90'].numpy())).reshape(len(a),-1).mean(1)
                mse=((truth-p[param+'_mean'].numpy())**2).reshape(len(a),-1).mean(1)
                return covered,mse
            pc,pm=per_case(preds[name]);oc,om=per_case(preds['previous'])
            paired[name][param]={}
            for label,diff in [('coverage_difference',pc-oc),('mse_difference',pm-om)]:
                paired[name][param][label]=float(diff.mean())
                paired[name][param][label+'_bootstrap95']=np.quantile(diff[boot].mean(1),[.025,.975]).tolist()
    summary={}
    for param in ['alpha','beta']:
        summary[param]={}
        for field in ['rmse','coverage90','mean_interval_width','interval_score90']:
            values=[all_metrics[f'seed{s}'][param][field] for s in protocol['seeds']]
            summary[param][field]={'mean':float(np.mean(values)),'sd_across_3_seeds':float(np.std(values,ddof=1)),'min':min(values),'max':max(values),'values':values}
    results={'models':all_metrics,'repeat_summary':summary,'paired_vs_previous':paired}
    (OUT/'metrics.json').write_text(json.dumps(results,indent=2));(OUT/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
    np.savez_compressed(OUT/'test_data.npz',**{k:v.numpy() for k,v in data.items()})
    (OUT/'evaluation_complete.json').write_text(json.dumps({'checkpoint_hashes_unchanged':all(digest(path)==locks[name]['sha256'] for name,(_,path) in arms.items()),'test_seed':340001,'default_checkpoint_unchanged':'results_brownian/joint_alpha_curved/model.pt'},indent=2))
    plot(all_metrics,diagnostics,protocol)
    report(all_metrics,diagnostics,summary,locks,cutpoints,protocol)


def plot(results,diagnostics,protocol):
    names=list(results);labels=['Previous','Current','Seed 201','Seed 202','Seed 203']
    fig,axes=plt.subplots(1,3,figsize=(15,4.5))
    for ax,param in zip(axes[:2],['alpha','beta']):
        means=np.array([results[n][param]['coverage90'] for n in names])*100
        ci=np.array([results[n][param]['coverage95_ci'] for n in names])*100
        ax.errorbar(np.arange(5),means,yerr=np.maximum(0,np.stack([means-ci[:,0],ci[:,1]-means])),fmt='o',capsize=4)
        ax.axhline(90,color='black',ls='--');ax.set_xticks(np.arange(5),labels,rotation=25)
        ax.set(title=f'{param}: 90% interval coverage',ylabel='Coverage (%)',ylim=(50,100))
    for name in names[1:]:axes[2].plot([15,45,75,105],np.array(results[name]['beta']['coverage_by_30days'])*100,marker='o',label=name)
    axes[2].axhline(90,color='black',ls='--');axes[2].set(xlabel='Day-block midpoint',ylabel='Coverage (%)',title='Beta coverage by 30-day block');axes[2].legend(fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'stability.png',dpi=160);plt.close(fig)


def report(results,diagnostics,summary,locks,cutpoints,protocol):
    rows=[]
    for name,r in results.items():
        rows.append(f"|{name}|{r['alpha']['coverage90']:.2%}|{r['beta']['coverage90']:.2%}|{r['alpha']['rmse']:.5f}|{r['beta']['rmse']:.5f}|")
    group_rows=[]
    names=[f'seed{s}' for s in protocol['seeds']]
    for category in ['case_total','peak_day','true_alpha_evaluation_only']:
        for group,entry in diagnostics[names[0]][category].items():
            ac=[diagnostics[n][category][group]['alpha_coverage90'] for n in names]
            bc=[diagnostics[n][category][group]['beta_coverage90'] for n in names]
            if entry['n']:
                group_rows.append(f"|{category}|{group}|{entry['n']}|{np.mean(ac):.2%}|{np.mean(bc):.2%}|")
    blocks=np.mean([results[n]['beta']['coverage_by_30days'] for n in names],axis=0)
    text='''# Joint α/β(t) VAE: repetition with three training seeds

## Scope of the experiment and separation of information

What is repeated is the training stage of the new curved joint posterior. All three runs start from the same frozen old coupled weights; the complete training history was not repeated independently from scratch. The initialization of the new networks, the draws/permutations in training, and the simulated training cases use different random numbers. The architecture, priors, fixed physical parameters, optimizer, learning-rate schedule, and budget stay the same: 160 epochs each, 2048 new case series per epoch, 16 ELBO draws. alpha is the unknown recovery rate, constant within an outbreak; beta is a Brownian path on the log scale; no temperature input.

Each run chooses its weights only by the ELBO on the same 512 validation series. The 2048 new test outbreaks (340001) were generated only after all three sets of weights had been locked and their hashes recorded, and all models are compared on the same outbreaks. The true parameters are used only for the test scores and the diagnosis, not for training, calibration, or model choice. All repetitions are reported; no best seed was picked, the current default model was not replaced, and nothing was trained again because of the test results.

The old model previous and the deployed version current are evaluated again on the same new test set. The three repetitions share one test set and do not count as 6144 independent test outbreaks. The 95% intervals of the coverage below come from a bootstrap over whole outbreaks; for details see metrics.json. The range over the three seeds reflects the variation of these training runs and is not a confidence interval.

## Results on the same new test set

|Model|α 90% coverage|β daily 90% coverage|α RMSE|β RMSE|
|---|---:|---:|---:|---:|
'''+ '\n'.join(rows)+f'''

Range over the three repetitions: α coverage {summary['alpha']['coverage90']['min']:.2%}–{summary['alpha']['coverage90']['max']:.2%}, β coverage {summary['beta']['coverage90']['min']:.2%}–{summary['beta']['coverage90']['max']:.2%}.

β coverage averaged over the three seeds on days 1–30, 31–60, 61–90, 91–120: {', '.join(f'{v:.2%}' for v in blocks)}. This is marginal coverage by day, not simultaneous coverage of the whole path.

## Diagnosis by groups fixed in advance

The thresholds for low/medium/high total case counts come from the validation cases only: {cutpoints}. The peak day is the first day with the largest observed count; series with several peaks or a flat shape need care. Groups by true alpha serve only to explain the evaluation and are not features for the encoder. All groupings are descriptive, without correction for multiple testing, and small groups do not support strong conclusions. In groups by true alpha in particular, the Bayesian intervals should not be expected to cover exactly 90% in every group; the grouping shows where estimates shrink and miss, and it must not be used directly to adjust the intervals.

|Grouping|Group|Outbreaks|Mean α coverage over three seeds|Mean β coverage over three seeds|
|---|---|---:|---:|---:|
'''+ '\n'.join(group_rows)+'''

For interval widths, the interval score (which penalizes both misses and excessive width), paired bootstrap differences from previous, and misses above/below, see metrics.json and diagnostics.json. Higher coverage alone does not show that a model has improved.

This round only tests how stable the training stage is with shared old weights, fixed priors, and a fixed simulation mechanism; performance on real data and reliability under misspecification are not shown. It still uses the complete 120 days of cases for retrospective smoothing, not online filtering. The default prediction weights remain the original curved version.
'''
    (OUT/'REPORT.md').write_text(text)

if __name__=='__main__':main()

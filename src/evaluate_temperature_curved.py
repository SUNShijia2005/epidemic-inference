"""Freeze observation-only selection, then compare on a new independent test."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
import temperature_beta_vae as T
import temperature_curved_vae as C
from evaluate_temperature_beta import scalar_metrics

@torch.no_grad()
def main():
    torch.set_num_threads(1)
    out=Path('results_temperature/curved');dest=out/'evaluation'
    dest.mkdir(exist_ok=True)
    # Prevent accidental test reuse from silently replacing the original evaluation.
    if (dest/'selection.json').exists():raise RuntimeError('Evaluation already started; preserve the frozen selection.')
    paths={'original':Path('results_temperature/improvement/fresh/model.pt'),**{n:out/n/'model.pt' for n in ['gaussian','curved']}}
    models={n:C.load_model(p) for n,p in paths.items()}
    yv,tv=T.observations(800,41002);scores={}
    for name,m in models.items():
        vals=[]
        for seed in range(61010,61015):
            with torch.random.fork_rng():
                torch.manual_seed(seed)
                vals.append(sum(C.elbo(m,yv[i:i+128],tv[i:i+128],64).item()*len(yv[i:i+128]) for i in range(0,len(yv),128))/len(yv))
        scores[name]={'mean':float(np.mean(vals)),'replicates':vals}
    # Check numerical integration on validation observations, before any test data.
    low=C.predict(models['curved'],yv[:16],tv[:16],4096)
    high=C.predict(models['curved'],yv[:16],tv[:16],16384)
    integration={k:float(np.max(np.abs(low[k]-high[k]))) for k in ['beta_mean','beta_lo90','beta_hi90','parameter_mean','parameter_lo90','parameter_hi90']}
    if integration['beta_mean']>.002 or max(integration['beta_lo90'],integration['beta_hi90'])>.003:
        raise RuntimeError(f'Posterior numerical integration needs more accuracy: {integration}')
    (dest/'integration_check.json').write_text(json.dumps(integration,indent=2))
    selected=min(scores,key=lambda n:scores[n]['mean'])
    selection={'selected':selected,'validation_scores':scores,'checkpoint':str(paths[selected]),'hashes':{n:hashlib.sha256(p.read_bytes()).hexdigest() for n,p in paths.items()},'test_seed':62003,'n_test':2000,'criterion':'observation validation ELBO, saved before new test generation'}
    (dest/'selection.json').write_text(json.dumps(selection,indent=2));print('SELECTION',selection,flush=True)
    data=T.simulate(2000,62003)
    beta=data['beta'].numpy();theta=data['theta'].numpy()
    np.savez_compressed(dest/'test_data.npz',**{k:v.numpy() for k,v in data.items()})
    result={'selection':selection,'models':{},'paired_vs_original':{}};per={}
    for name,m in models.items():
        if name=='curved':p=C.predict(m,data['y'],data['temperature'])
        else:
            exact=T.Model();exact.load_state_dict({k:v for k,v in m.state_dict().items() if not k.startswith('enc.curve_head.')});exact.eval()
            p=T.predict(exact,data['y'],data['temperature'])
        np.savez_compressed(dest/f'{name}.npz',**p)
        row={'beta_path':scalar_metrics(p['beta_mean'],p['beta_lo90'],p['beta_hi90'],beta),'parameters':{par:scalar_metrics(p['parameter_mean'][:,j],p['parameter_lo90'][:,j],p['parameter_hi90'][:,j],theta[:,j]) for j,par in enumerate(['beta0','alpha','kappa'])}}
        mse=((p['beta_mean']-beta)**2).mean(1);cover=((p['beta_lo90']<=beta)&(beta<=p['beta_hi90'])).mean(1)
        row['median_relative_rmse']=float(np.median(np.sqrt(mse)/beta.mean(1)))
        row['kappa_sign_accuracy']=float(np.mean((p['parameter_mean'][:,2]>=0)==(theta[:,2]>=0)))
        row['log_relative_change_rmse']=float(np.sqrt(np.mean(((p['parameter_mean'][:,2]-theta[:,2])[:,None]*T.temperature_feature(data['temperature']).numpy())**2)))
        row['average_band_width']=float((p['beta_hi90']-p['beta_lo90']).mean())
        per[name]={'mse':mse,'coverage':cover};result['models'][name]=row
    rng=np.random.default_rng(62004);ix=rng.integers(0,len(beta),(2000,len(beta)))
    for name in models:
        if name=='original':continue
        dm=per[name]['mse']-per['original']['mse'];dc=per[name]['coverage']-per['original']['coverage']
        result['paired_vs_original'][name]={'mse_difference':float(dm.mean()),'mse_difference_bootstrap95':np.quantile(dm[ix].mean(1),[.025,.975]).tolist(),'coverage_difference':float(dc.mean()),'coverage_difference_bootstrap95':np.quantile(dc[ix].mean(1),[.025,.975]).tolist(),'fraction_curves_lower_rmse':float(np.mean(dm<0))}
    (dest/'evaluation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()

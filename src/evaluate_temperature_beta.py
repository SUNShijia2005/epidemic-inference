"""Validate selection before untouched test; evaluate beta(t), not just cases."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
import temperature_beta_vae as T


def scalar_metrics(mean,lo,hi,truth):
    return {'corr':float(np.corrcoef(mean.ravel(),truth.ravel())[0,1]),
            'rmse':float(np.sqrt(np.mean((mean-truth)**2))),
            'bias':float(np.mean(mean-truth)),
            'cover90':float(np.mean((lo<=truth)&(truth<=hi)))}


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    root=Path('results_temperature');out=root/'evaluation';out.mkdir(parents=True,exist_ok=True)
    paths={str(seed):root/f'seed{seed}/model.pt' for seed in [11,29]}
    models={k:T.load_model(v) for k,v in paths.items()}
    yv,tv=T.observations(800,41002);scores={}
    for name,model in models.items():
        vals=[]
        for seed in range(43000,43005):
            with torch.random.fork_rng():
                torch.manual_seed(seed)
                vals.append(sum(T.elbo(model,yv[i:i+128],tv[i:i+128],64).item()*len(yv[i:i+128]) for i in range(0,len(yv),128))/len(yv))
        scores[name]={'mean':float(np.mean(vals)),'replicates':vals}
    selected=min(scores,key=lambda n:scores[n]['mean'])
    selection={'selected_seed':int(selected),'checkpoint':str(paths[selected]),
               'sha256':hashlib.sha256(paths[selected].read_bytes()).hexdigest(),'validation_scores':scores,
               'test_seed':41003,'n_test':1000,
               'criterion':'Mean observation-only validation ELBO; choice saved before test generation'}
    (out/'selection.json').write_text(json.dumps(selection,indent=2));print('SELECTION',selection,flush=True)
    data=T.simulate(1000,41003)
    beta=data['beta'].numpy();theta=data['theta'].numpy();y=data['y'].numpy()
    np.savez_compressed(out/'test_data.npz',**{k:v.numpy() for k,v in data.items()})
    result={'selection':selection,'models':{}}
    for name,model in models.items():
        pred=T.predict(model,data['y'],data['temperature'])
        np.savez_compressed(out/f'predictions_seed{name}.npz',**pred)
        row={'parameters':{}}
        for j,par in enumerate(['beta0','alpha','kappa']):
            row['parameters'][par]=scalar_metrics(pred['parameter_mean'][:,j],pred['parameter_lo90'][:,j],pred['parameter_hi90'][:,j],theta[:,j])
        row['beta_path']=scalar_metrics(pred['beta_mean'],pred['beta_lo90'],pred['beta_hi90'],beta)
        errors=np.sqrt(np.mean((pred['beta_mean']-beta)**2,1))
        row['beta_path']['per_curve_rmse_quantiles']=np.quantile(errors,[.1,.5,.9,.95]).tolist()
        row['beta_path']['median_relative_curve_rmse']=float(np.median(errors/beta.mean(1)))
        observed=y>=5
        row['beta_path']['days_with_at_least_5_cases']=scalar_metrics(pred['beta_mean'][observed],pred['beta_lo90'][observed],pred['beta_hi90'][observed],beta[observed])
        feature=T.temperature_feature(data['temperature']).numpy()
        true_change=theta[:,2,None]*feature;estimated_change=pred['parameter_mean'][:,2,None]*feature
        row['beta_path']['log_relative_change_rmse']=float(np.sqrt(np.mean((true_change-estimated_change)**2)))
        row['kappa_sign_accuracy_all']=float(np.mean((theta[:,2]>=0)==(pred['parameter_mean'][:,2]>=0)))
        mask=np.abs(theta[:,2])>=.15
        row['kappa_sign_accuracy_abs_true_at_least_015']=float(np.mean((theta[mask,2]>=0)==(pred['parameter_mean'][mask,2]>=0)))
        row['count_abs_true_kappa_at_least_015']=int(mask.sum())
        row['whole_curve_inside_pointwise_band']=float(np.mean(((pred['beta_lo90']<=beta)&(beta<=pred['beta_hi90'])).all(1)))
        # Resample entire trajectories, not correlated days, for uncertainty.
        rng=np.random.default_rng(43006)
        indices=rng.integers(0,len(beta),size=(2000,len(beta)))
        mse_per_curve=errors**2
        oracle_mse=((beta-beta.mean(1,keepdims=True))**2).mean(1)
        cover_per_curve=((pred['beta_lo90']<=beta)&(beta<=pred['beta_hi90'])).mean(1)
        row['beta_path']['rmse_bootstrap95']=np.quantile(np.sqrt(mse_per_curve[indices].mean(1)),[.025,.975]).tolist()
        row['beta_path']['coverage_bootstrap95']=np.quantile(cover_per_curve[indices].mean(1),[.025,.975]).tolist()
        row['beta_path']['mse_minus_oracle_constant_bootstrap95']=np.quantile((mse_per_curve-oracle_mse)[indices].mean(1),[.025,.975]).tolist()
        result['models'][name]=row;print(name,json.dumps(row),flush=True)
    # An evaluation-only lower bound for any constant curve; not a deployable estimator.
    constant=beta.mean(1,keepdims=True)
    result['oracle_constant_beta_rmse']=float(np.sqrt(np.mean((constant-beta)**2)))
    result['true_beta_peak_to_trough_ratio_quantiles']=np.quantile(beta.max(1)/beta.min(1),[.1,.5,.9]).tolist()
    # Select display cases before examining quality: always indices 0 through 5.
    selected_pred=np.load(out/f'predictions_seed{selected}.npz')
    mu=torch.tensor(selected_pred['mu'][:6]);L=torch.tensor(selected_pred['L'][:6])
    torch.manual_seed(43005)
    z=mu[None]+torch.einsum('bij,sbj->sbi',L,torch.randn(256,6,3))
    ppmean=T.observation_mean(z.reshape(-1,3),data['temperature'][:6].repeat(256,1)).reshape(256,6,120)
    # Only posterior predictive drawing, no optimization and no truth supplied.
    ppdraw=torch.distributions.NegativeBinomial(total_count=10.,logits=ppmean.log()-np.log(10.)).sample()
    np.savez_compressed(out/'example_reconstruction.npz',indices=np.arange(6),
        mean=ppmean.mean(0).numpy(),lo90=torch.quantile(ppdraw,.05,dim=0).numpy(),hi90=torch.quantile(ppdraw,.95,dim=0).numpy())
    (out/'evaluation.json').write_text(json.dumps(result,indent=2))
    print('COMPLETE; no model or inference changed after seeing test results.',flush=True)


if __name__=='__main__':main()

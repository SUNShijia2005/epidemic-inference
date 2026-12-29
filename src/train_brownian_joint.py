"""Train unknown alpha jointly with beta(t), observation ELBO only."""
import json,time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import brownian_joint_vae as J
import brownian_temporal_vae as OLD
from brownian_joint_elbo import objective
OUT=Path('results_brownian/joint_alpha')

@torch.no_grad()
def validation(m,y):
    with torch.random.fork_rng():
        torch.manual_seed(183002)
        return sum(objective(m,b,32).item()*len(b) for b in y.split(32))/len(y)

def main():
    if OUT.exists():raise FileExistsError(OUT)
    OUT.mkdir(parents=True);torch.set_num_threads(1);torch.manual_seed(181)
    model=J.Model();oldck=torch.load('results_brownian/temporal_repeat/seed157/model.pt',weights_only=False)
    state={k:v for k,v in oldck['model'].items() if k not in ['A','eye']}
    missing=model.load_state_dict(state,strict=False)
    assert set(missing.missing_keys)=={'A','eye','alpha_head.0.weight','alpha_head.0.bias','alpha_head.2.weight','alpha_head.2.bias'}
    protocol={'architecture':'joint_alpha_temporal','unknowns':['beta_0:119','alpha'],
        'alpha_prior':'log(alpha) ~ N(log(0.2),0.2^2); one unknown constant per epidemic',
        'beta_prior':'same Brownian log beta as previous','fixed':{'rho':.1,'k':10,'population':100000,'I0':20,'sigma_beta':.05},
        'posterior':'joint Gaussian in 121 whitened coordinates, precision I+UU.T rank24; includes beta-alpha dependence',
        'epochs':80,'train_per_epoch':2048,'train_seeds':[182000,182079],'validation_seed':183001,'validation_size':512,
        'test_seed':183003,'test_size':2048,'objective':'ordinary observation ELBO only','truth_labels':False,
        'MCMC_teacher':False,'calibration':False,'inference':'one forward, no per-case optimization',
        'warm_start':'previous beta encoder; alpha head initialized at prior'}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    yv=J.simulate(512,183001)['y'];params=list(model.temporal.parameters())+list(model.alpha_head.parameters())
    opt=torch.optim.Adam(params,lr=.0003);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,80,eta_min=.00002)
    best=float('inf');history=[];start=time.time()
    for epoch in range(80):
        model.train();y=J.simulate(2048,182000+epoch)['y'];total=0
        for ix in torch.randperm(len(y)).split(64):
            loss=objective(model,y[ix],16)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,10);opt.step();total+=loss.item()*len(ix)
        sched.step()
        if epoch%10==0 or epoch==79:
            model.eval();v=validation(model,yv)
            row={'epoch':epoch+1,'train_negative_elbo':total/len(y),'validation_negative_elbo':v,'seconds':time.time()-start}
            history.append(row);print(row,flush=True)
            if v<best:
                best=v;torch.save({'model':model.state_dict(),'architecture':'joint_alpha_temporal','epoch':epoch+1,'validation':v,'protocol':protocol},OUT/'model.pt')
            (OUT/'history.json').write_text(json.dumps(history,indent=2))
    ck=torch.load(OUT/'model.pt',weights_only=False);model.load_state_dict(ck['model']);model.eval()
    (OUT/'selection.json').write_text(json.dumps({'epoch':ck['epoch'],'validation':best,'test_not_yet_generated':True}))
    data=J.simulate(2048,183003);p=J.predict(model,data['y'])
    previous=OLD.Model();previous.load_state_dict(oldck['model']);previous.eval();old=OLD.predict(previous,data['y'])
    truth=data['beta'];a=data['alpha'];coverage=((truth>=p['beta_lo90'])&(truth<=p['beta_hi90'])).float()
    metrics={'beta_rmse':(truth-p['beta_mean']).square().mean().sqrt().item(),'beta_coverage90':coverage.mean().item(),
        'beta_width90':(p['beta_hi90']-p['beta_lo90']).mean().item(),
        'beta_coverage_by_30days':[coverage[:,i:i+30].mean().item() for i in range(0,120,30)],
        'alpha_rmse':(a-p['alpha_mean']).square().mean().sqrt().item(),
        'alpha_correlation':float(np.corrcoef(a.numpy(),p['alpha_mean'].numpy())[0,1]),
        'alpha_coverage90':((a>=p['alpha_lo90'])&(a<=p['alpha_hi90'])).float().mean().item(),
        'alpha_width90':(p['alpha_hi90']-p['alpha_lo90']).mean().item(),
        'alpha_prior_mean_rmse':(a-np.exp(J.ALPHA_M+.5*J.ALPHA_S**2)).square().mean().sqrt().item(),
        'mean_abs_beta_alpha_log_correlation':p['beta_alpha_log_correlation'].abs().mean().item(),
        'fixed_alpha_old_model_on_same_variable_alpha_data':{'beta_rmse':(truth-old['beta_mean']).square().mean().sqrt().item(),
            'beta_coverage90':((truth>=old['beta_lo90'])&(truth<=old['beta_hi90'])).float().mean().item(),
            'note':'misspecified alpha=.2 baseline, not an equal-information model comparison'}}
    (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics,indent=2),flush=True)
    np.savez_compressed(OUT/'test_data.npz',**{k:v.numpy() for k,v in data.items()});np.savez_compressed(OUT/'predictions.npz',**{k:v.numpy() for k,v in p.items()})
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    axes[0].scatter(a,p['alpha_mean'],s=5,alpha=.25);lim=[min(a.min(),p['alpha_mean'].min()).item(),max(a.max(),p['alpha_mean'].max()).item()]
    axes[0].plot(lim,lim,'k--');axes[0].set(xlabel='True alpha',ylabel='Posterior mean alpha',title='Unknown constant alpha: 2048 test epidemics')
    axes[1].plot(truth[0],color='black',label='True beta');axes[1].plot(p['beta_mean'][0],label='Joint VAE');axes[1].fill_between(np.arange(120),p['beta_lo90'][0],p['beta_hi90'][0],alpha=.2)
    axes[1].set(xlabel='Day',ylabel='Beta',title='First test curve (not selected)');axes[1].legend();fig.tight_layout();fig.savefig(OUT/'recovery.png',dpi=160);plt.close(fig)
    (OUT/'REPORT.md').write_text(f'''# Unknown alpha and Brownian beta(t): joint VAE

The alpha of each outbreak is now unknown but constant within it. Prior log(alpha)~N(log(0.2),0.2²), the alpha prior of the earlier models. beta(t) is still a Brownian path on the log scale. rho=0.1, k=10, population 100000, 20 initial infections, and the fluctuation size 0.05 of beta are still known. There is no temperature input.

The encoder directly returns a 121-dimensional joint Gaussian approximation of the posterior (120 coordinates for the initial value/increments of beta and 1 for alpha). In the precision matrix I+UUᵀ the alpha row can be correlated with the beta rows, so these are not two independent posteriors. The time-series encoder and the new alpha output head are trained together; the old network for the initial value is frozen. The SIR decoder uses the drawn unknown alpha instead of the fixed 0.2.

Training uses only the ELBO of the cases: no labels of true parameters, no MCMC teacher, no interval calibration. For new cases, one forward pass gives posterior summaries of beta and alpha and their correlation on the log scale. Training took 80 epochs with 2048 newly simulated curves each; on 512 validation curves, epoch {ck['epoch']} was chosen by the ELBO alone, and only then were 2048 new test curves generated.

- beta path RMSE: {metrics['beta_rmse']:.5f}
- beta daily 90% interval coverage: {metrics['beta_coverage90']:.2%}
- alpha RMSE: {metrics['alpha_rmse']:.5f}
- alpha correlation: {metrics['alpha_correlation']:.4f}
- alpha 90% interval coverage: {metrics['alpha_coverage90']:.2%}
- RMSE of the alpha prior mean, without looking at the cases: {metrics['alpha_prior_mean_rmse']:.5f}

The results of the old fixed-alpha model on the same data with unknown alpha are in metrics.json; they only show what happens when alpha is fixed wrongly. The earlier coverage on data with known alpha cannot be compared directly with this round. This round has a single training seed and simulations from the same mechanism; beta and alpha are easier to confuse, and neither identifiability nor an accurate posterior is guaranteed.
''')

if __name__=='__main__':main()

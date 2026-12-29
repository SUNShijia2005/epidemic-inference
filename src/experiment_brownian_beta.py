"""Train, select on validation ELBO, and evaluate once on an independent test set."""
import argparse,json,time
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import brownian_beta_vae as B

@torch.no_grad()
def validate(model,y):
    with torch.random.fork_rng():
        torch.manual_seed(73002)
        return sum(B.elbo(model,b,16).item()*len(b) for b in y.split(64))/len(y)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--epochs',type=int,default=60)
    ap.add_argument('--train-size',type=int,default=2048)
    ap.add_argument('--test-size',type=int,default=512)
    ap.add_argument('--out',default='results_brownian/pilot')
    a=ap.parse_args()
    if min(a.epochs,a.train_size,a.test_size)<1:raise ValueError('Sizes and epochs must be positive')
    out=Path(a.out)
    if (out/'model.pt').exists():raise FileExistsError('Choose a fresh output directory to preserve previous results')
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.manual_seed(73)
    train=B.simulate(a.train_size,71001)['y'];val=B.simulate(256,71002)['y']
    model=B.Model();model.fit_scaler(train)
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=.00005)
    best=float('inf');history=[];start=time.time()
    for epoch in range(a.epochs):
        model.train();total=0
        for ix in torch.randperm(len(train)).split(64):
            loss=B.elbo(model,train[ix])
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10);opt.step()
            total+=loss.item()*len(ix)
        sched.step()
        if epoch%5==0 or epoch==a.epochs-1:
            model.eval();score=validate(model,val)
            row={'epoch':epoch+1,'negative_elbo_train':total/len(train),'negative_elbo_validation':score,'seconds':time.time()-start}
            history.append(row);print(row,flush=True)
            if score<best:
                best=score
                torch.save({'model':model.state_dict(),'epoch':epoch+1,'validation_negative_elbo':score,
                    'config':vars(a),'fixed':{'alpha':B.ALPHA,'rho':B.RHO,'sigma_beta':B.SIGMA,'k':B.H.NB_K,
                    'population':B.H.N_POP,'I0':B.H.I0,'days':B.DAYS,'dt':1,'substeps':B.H.SUBSTEP},
                    'seeds':{'train':71001,'validation':71002,'test':71003,'model':73},
                    'objective':'ordinary observation ELBO; no trajectory labels','inference':'full-series smoothing'},out/'model.pt')
            (out/'history.json').write_text(json.dumps(history,indent=2))
    ck=torch.load(out/'model.pt',weights_only=False);model.load_state_dict(ck['model']);model.eval()
    test=B.simulate(a.test_size,71003)
    before=time.perf_counter();p=B.predict(model,test['y']);duration=time.perf_counter()-before
    truth=test['beta'];est=p['beta_mean'];covered=(truth>=p['beta_lo90'])&(truth<=p['beta_hi90'])
    t=torch.arange(B.DAYS);prior_var=B.INITIAL_SD**2+B.SIGMA**2*t
    prior_mean=torch.exp(B.LOG_INITIAL+.5*prior_var)
    prior_lo=torch.exp(B.LOG_INITIAL-1.644853627*prior_var.sqrt());prior_hi=torch.exp(B.LOG_INITIAL+1.644853627*prior_var.sqrt())
    metrics={'selected_epoch':ck['epoch'],'test_size':a.test_size,'beta_rmse':(est-truth).square().mean().sqrt().item(),
        'log_beta_rmse':(est.log()-truth.log()).square().mean().sqrt().item(),
        'pointwise_90_coverage':covered.float().mean().item(),'mean_90_width':(p['beta_hi90']-p['beta_lo90']).mean().item(),
        'prior_only_rmse':(prior_mean-truth).square().mean().sqrt().item(),
        'prior_only_90_coverage':((truth>=prior_lo)&(truth<=prior_hi)).float().mean().item(),
        'encoder_seconds_total':duration,'training_seconds':time.time()-start,
        'coverage_by_30_days':[covered[:,i:i+30].float().mean().item() for i in range(0,120,30)]}
    np.savez_compressed(out/'predictions.npz',**{k:v.numpy() for k,v in p.items()},**{k:v.numpy() for k,v in test.items()})
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    fig,axes=plt.subplots(2,3,figsize=(13,7),sharex=True)
    for i,ax in enumerate(axes.flat):
        if i>=len(truth):
            ax.set_visible(False);continue
        ax.plot(truth[i],color='black',label='True beta')
        ax.plot(est[i],color='tab:blue',label='Posterior mean')
        ax.fill_between(np.arange(120),p['beta_lo90'][i],p['beta_hi90'][i],alpha=.25,label='Pointwise 90% interval')
        ax.set(title=f'Test curve {i+1}',xlabel='Day',ylabel='Transmission rate')
    axes.flat[0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'beta_recovery.png',dpi=160);plt.close(fig)
    report=f'''# Brownian log β: first feasibility experiment

β uses no temperature input. Initial value of log β ~ N(log(0.35), 0.25²), daily increments after that ~ N(0, 0.05²). β is constant within each day.
Fixed: α=0.2, ρ=0.1, k=10, population 100000, 20 initial infections; 120 days with two Euler substeps per day. The size of the random fluctuations is fixed and known.

The encoder reads the complete case series and returns a Gaussian posterior of the 120 standardized initial value/increments (diagonal covariance plus a rank-8 correction); summing them gives a correlated posterior of the path. This is retrospective smoothing. The mechanistic SIR decoder learns no extra residual.
Training uses only the likelihood of the cases and the ordinary ELBO; the true paths are used only in the test. The validation ELBO chose epoch {ck['epoch']}. Training/validation/test seeds 71001/71002/71003; another evaluation with the same seed does not count as a new independent test.

- Independent test curves: {a.test_size}
- β daily RMSE: {metrics['beta_rmse']:.5f}
- RMSE of the prior mean, without looking at the cases: {metrics['prior_only_rmse']:.5f}
- Daily 90% interval coverage: {metrics['pointwise_90_coverage']:.2%}
- Mean interval width: {metrics['mean_90_width']:.5f}
- Coverage for each block of 30 days: {metrics['coverage_by_30_days']}

The figure shows the first 6 test curves, fixed in advance, not the best cases. The intervals are marginal by day, not a simultaneous band for the whole path.
This is a small feasibility experiment with one seed and the same mechanism for simulation and fitting. A particle smoother, the accuracy of the numerical integration, and model misspecification have not been tested, so an accurate posterior or an advantage over particle methods cannot be claimed. After the end of the epidemic the cases carry less information, and β may be determined mainly by the prior.
'''
    (out/'REPORT.md').write_text(report)
    print(json.dumps(metrics,indent=2),flush=True)

if __name__=='__main__':main()

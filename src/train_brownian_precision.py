import json,time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import brownian_beta_vae as B
import brownian_precision_vae as M
OUT=Path('results_brownian/precision')

@torch.no_grad()
def score(m,y):
    with torch.random.fork_rng():
        torch.manual_seed(96002)
        return sum(M.elbo(m,b,16).item()*len(b) for b in y.split(32))/len(y)

def main():
    if OUT.exists():raise FileExistsError(OUT)
    OUT.mkdir(parents=True);torch.set_num_threads(1);torch.manual_seed(93)
    protocol={'epochs':100,'train_per_epoch':1024,'fresh_seeds':[95000,95099],'validation_seed':96001,
        'test_seed':96003,'test_size':1024,'model_seed':93,'draws':8,'batch_size':32,
        'objective':'ordinary observation ELBO, no truth supervision or interval rescaling',
        'posterior':'Gaussian in whitened Brownian increments; precision I+UU.T, rank24',
        'mean':'frozen old encoder mean plus trainable residual','selection':'validation negative ELBO only'}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    ck=torch.load('results_brownian/continuation/fresh/model.pt',weights_only=False)
    model=M.Model();model.base.load_state_dict(ck['model'])
    val=B.simulate(256,96001)['y'];opt=torch.optim.Adam(model.net.parameters(),lr=.0005)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,100,eta_min=.00002)
    best=float('inf');history=[];start=time.time()
    for ep in range(100):
        model.train();y=B.simulate(1024,95000+ep)['y'];total=0
        for ix in torch.randperm(len(y)).split(32):
            loss=M.elbo(model,y[ix],8)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite ELBO')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.net.parameters(),10);opt.step();total+=loss.item()*len(ix)
        sched.step()
        if ep%10==0 or ep==99:
            model.eval();v=score(model,val);row={'epoch':ep+1,'train':total/len(y),'validation':v,'seconds':time.time()-start}
            history.append(row);print(row,flush=True)
            if v<best:
                best=v;torch.save({'model':model.state_dict(),'epoch':ep+1,'validation':v,'protocol':protocol},OUT/'model.pt')
            (OUT/'history.json').write_text(json.dumps(history,indent=2))
    ck=torch.load(OUT/'model.pt',weights_only=False);model.load_state_dict(ck['model']);model.eval()
    (OUT/'selection.json').write_text(json.dumps({'epoch':ck['epoch'],'validation':best,'test_not_yet_generated':True}))
    test=B.simulate(1024,96003);np.savez_compressed(OUT/'test_data.npz',**{k:v.numpy() for k,v in test.items()})
    predictions={'previous':B.predict(model.base,test['y']),'precision':M.predict(model,test['y'])}
    metrics={};truth=test['beta'];rng=np.random.default_rng(96004);ix=rng.integers(0,1024,(1000,1024))
    for name,p in predictions.items():
        coverage=((truth>=p['beta_lo90'])&(truth<=p['beta_hi90'])).float()
        metrics[name]={'rmse':(truth-p['beta_mean']).square().mean().sqrt().item(),'coverage90':coverage.mean().item(),
            'coverage95_ci':np.quantile(coverage.mean(1).numpy()[ix].mean(1),[.025,.975]).tolist(),
            'width90':(p['beta_hi90']-p['beta_lo90']).mean().item(),
            'coverage_30days':[coverage[:,i:i+30].mean().item() for i in range(0,120,30)]}
        np.savez_compressed(OUT/(name+'.npz'),**{k:v.numpy() for k,v in p.items()})
    (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics,indent=2),flush=True)
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for i,ax in enumerate(axes.flat):
        p=predictions['precision'];ax.plot(truth[i],color='black',label='True beta');ax.plot(predictions['previous']['beta_mean'][i],ls='--',color='tab:orange',label='Previous')
        ax.plot(p['beta_mean'][i],color='tab:blue',label='Precision posterior');ax.fill_between(np.arange(120),p['beta_lo90'][i],p['beta_hi90'][i],alpha=.25)
        ax.set(title=f'Test curve {i+1}',xlabel='Day',ylabel='Beta')
    axes.flat[0].legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
    rows='\n'.join(f"|{name}|{v['rmse']:.5f}|{v['coverage90']:.2%}|{v['width90']:.5f}|" for name,v in metrics.items())
    (OUT/'REPORT.md').write_text(f'''# Brownian β: experiment on the posterior structure of the path

A Gaussian posterior is used on the standardized Brownian increments, with precision matrix I+UUᵀ where U has 24 columns. Only a 24-dimensional subspace shrinks; all other directions keep the prior variance. The covariance comes from a Cholesky factorization and keeps the full correlation over time. The mean is the old encoder (frozen) plus a new learnable residual. This is still a restricted Gaussian family, not the exact posterior.

The physical model, the size of the fluctuations, and the SIR decoder are unchanged. No temperature is used. Only the ordinary ELBO of the cases is optimized, without β labels and without adjusting interval quantiles. 100 epochs with 1024 newly simulated series each. The validation set (seed 96001) chose epoch {ck['epoch']}; then an independent test set of 1024 curves (96003) was generated. The old model was evaluated again on the same test set.

|Method|β RMSE|Daily 90% coverage|Mean interval width|
|---|---:|---:|---:|
{rows}

For the coverage by period and 95% confidence intervals from a bootstrap over whole curves, see metrics.json. The figure shows the first 6 test curves, fixed in advance. This compares the new candidate with the old model; there was no control of the old structure with the same extra training, so the gain cannot be attributed to the structure alone. Only one model seed and simulations with the same mechanism were tested; repeated seeds, a particle smoother as reference, and misspecification experiments are still needed. An average coverage near 90% would not mean that every outbreak or every period is calibrated.
''')

if __name__=='__main__':main()

"""Matched extra-training budgets for old MLP and temporal encoder, ELBO only."""
import json,time,copy
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import brownian_beta_vae as B
import brownian_precision_vae as P
import brownian_temporal_vae as T
from brownian_fast_elbo import objective
OUT=Path('results_brownian/temporal')
EPOCHS=100

@torch.no_grad()
def validation(m,y):
    with torch.random.fork_rng():
        torch.manual_seed(130002)
        return sum(objective(m,b,32).item()*len(b) for b in y.split(32))/len(y)

def main():
    if OUT.exists():raise FileExistsError(OUT)
    OUT.mkdir(parents=True);torch.set_num_threads(1)
    original=torch.load('results_brownian/precision/model.pt',weights_only=False)
    protocol={'epochs':EPOCHS,'curves_per_epoch':2048,'train_seeds':[131000,131099],'validation_seed':130001,
        'test_seed':130003,'test_size':2048,'draws':16,'batch':64,'model_seed':133,'lr':.0003,
        'objective':'ordinary observation ELBO only','beta_labels':False,'MCMC_teacher':False,'calibration':False,
        'inference':'one encoder forward; no per-case optimization','posterior':'Gaussian precision I+UU.T rank24',
        'selection':'minimum validation negative ELBO including initial model, before test generation'}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    val=B.simulate(512,130001)['y'];baseline=P.Model();baseline.load_state_dict(original['model']);baseline.eval()
    initial_score=validation(baseline,val);models={'original':baseline};scores={'original':initial_score}
    for arm in ['continued_mlp','temporal']:
        torch.manual_seed(133)
        if arm=='temporal':
            model=T.Model();model.base.load_state_dict(original['model']);params=model.temporal.parameters()
        else:model=P.Model();model.load_state_dict(original['model']);params=model.net.parameters()
        parameters=list(params);opt=torch.optim.Adam(parameters,lr=.0003)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00002)
        dest=OUT/arm;dest.mkdir();best=initial_score;history=[];start=time.time()
        def save(ep):
            torch.save({'model':model.state_dict(),'epoch':ep,'validation':best,'architecture':arm,
                'protocol':protocol},dest/'model.pt')
        save(0)
        # Same permutations and Monte Carlo stream across arms.
        torch.manual_seed(134)
        for epoch in range(EPOCHS):
            model.train();y=B.simulate(2048,131000+epoch)['y'];total=0
            for ix in torch.randperm(len(y)).split(64):
                loss=objective(model,y[ix],16)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite ELBO')
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(parameters,10);opt.step();total+=loss.item()*len(ix)
            sched.step()
            if epoch%10==0 or epoch==EPOCHS-1:
                model.eval();score=validation(model,val)
                row={'epoch':epoch+1,'training_negative_elbo':total/len(y),'validation_negative_elbo':score,'seconds':time.time()-start}
                history.append(row);print(arm,row,flush=True)
                if score<best:best=score;save(epoch+1)
                (dest/'history.json').write_text(json.dumps(history,indent=2))
        ck=torch.load(dest/'model.pt',weights_only=False);model.load_state_dict(ck['model']);model.eval();models[arm]=model;scores[arm]=best
    winner=min(scores,key=scores.get)
    (OUT/'selection.json').write_text(json.dumps({'validation_scores':scores,'winner':winner,'test_not_yet_generated':True},indent=2))
    data=B.simulate(2048,130003);truth=data['beta'];preds={};metrics={}
    rng=np.random.default_rng(130004);bootstrap=rng.integers(0,2048,(500,2048))
    for arm,m in models.items():
        # One forward per inference batch; covariance propagation only, no SIR at inference.
        start=time.perf_counter();p=P.predict(m,data['y']);elapsed=time.perf_counter()-start;preds[arm]=p
        cover=((truth>=p['beta_lo90'])&(truth<=p['beta_hi90'])).float()
        metrics[arm]={'beta_rmse':(truth-p['beta_mean']).square().mean().sqrt().item(),
            'coverage90':cover.mean().item(),'width90':(p['beta_hi90']-p['beta_lo90']).mean().item(),
            'coverage95_ci':np.quantile(cover.mean(1).numpy()[bootstrap].mean(1),[.025,.975]).tolist(),
            'coverage_by_30days':[cover[:,i:i+30].mean().item() for i in range(0,120,30)],'predict_seconds_2048':elapsed}
        np.savez_compressed(OUT/(arm+'.npz'),**{k:v.numpy() for k,v in p.items()})
    np.savez_compressed(OUT/'test_data.npz',**{k:v.numpy() for k,v in data.items()})
    (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics,indent=2),flush=True)
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for i,ax in enumerate(axes.flat):
        p=preds[winner];ax.plot(truth[i],color='black',label='True beta');ax.plot(preds['original']['beta_mean'][i],ls='--',color='tab:orange',label='Original encoder')
        ax.plot(p['beta_mean'][i],color='tab:blue',label=winner);ax.fill_between(np.arange(120),p['beta_lo90'][i],p['beta_hi90'][i],alpha=.2)
        ax.set(title=f'Test curve {i+1}',xlabel='Day',ylabel='Beta')
    axes.flat[0].legend(fontsize=7);fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
    rows='\n'.join(f"|{k}|{v['beta_rmse']:.5f}|{v['coverage90']:.2%}|{v['width90']:.5f}|" for k,v in metrics.items())
    (OUT/'REPORT.md').write_text(f'''# VAE encoder improvement: inference with one forward pass

The Brownian log β prior, the fixed values of the other physical parameters, the SIR decoder, the Gaussian posterior with rank-24 precision, and the ordinary ELBO are kept. New is a time-series encoder with dilated convolutions. It reads the level of the cases, changes between neighboring days, locally smoothed values, cumulative cases, the position in time, and the initial output of the old encoder, and it directly returns corrections of the path center and the precision factor. All additional inputs are computed from the cases or the fixed time grid, without extra observations.

The old weights serve as a frozen initial network; the new time-series network is trained with the ordinary ELBO. A prediction is one forward pass through a fixed computation graph: no SIR run, no optimization, no reading of MCMC results or true values, no calibrator. The C++ function used in training only speeds up the original SIR likelihood and gradient, was checked against PyTorch element by element, and does no sampling or teaching.

Comparison with the same budget: continued training of the original MLP and the new time-series network, 100 epochs each, with the same 2048 new case series per epoch, the same permutations and Monte Carlo streams, 16 draws, and batch size 64. The optimizer settings are the same; the number of parameters and the wall-clock time differ. The validation set of 512 series (130001) chooses the weights by the negative ELBO only and includes the original model. Validation scores: {scores}; selected: {winner}. The 2048 new test curves (130003) were generated only afterwards, and the true β is used only for the evaluation.

|Model|β RMSE↓|Raw 90% interval coverage|Mean width|
|---|---:|---:|---:|
{rows}

All results come from inference with one pass of the encoder, without calibration on true values, MCMC post-processing, or optimization for individual outbreaks. The figure always shows the first 6 test curves. The results rest on one training seed and simulations with the same mechanism and prove neither performance on real data nor an accurate posterior. For coverage by period, bootstrap intervals over curves, and batch inference times, see metrics.json.
''')

if __name__=='__main__':main()

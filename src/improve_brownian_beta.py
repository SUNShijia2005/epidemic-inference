"""Matched continuation arms, validation-only selection, then fresh paired test."""
import json,time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import brownian_beta_vae as B

OUT=Path('results_brownian/continuation')
EPOCHS=120

@torch.no_grad()
def validation(model,y):
    with torch.random.fork_rng():
        torch.manual_seed(83002)
        return sum(B.elbo(model,b,32).item()*len(b) for b in y.split(64))/len(y)


def main():
    if OUT.exists():raise FileExistsError(OUT)
    OUT.mkdir(parents=True)
    protocol={'epochs_per_arm':EPOCHS,'curves_per_epoch':2048,'draws':8,'batch':64,
        'learning_rate':.0003,'minimum_learning_rate':.00002,'validation_seed':71002,
        'fresh_train_seeds':[82000,82000+EPOCHS-1],'test_seed':81003,'test_size':1024,
        'initial_checkpoint':'results_brownian/pilot/model.pt','selection':'lowest validation negative ELBO including initial checkpoint',
        'objective':'ordinary observation ELBO, no truth labels','test_used_for_selection':False}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    torch.set_num_threads(1)
    initial=torch.load(protocol['initial_checkpoint'],weights_only=False)
    val=B.simulate(256,71002)['y'];fixed=B.simulate(2048,71001)['y']
    models={};baseline=B.Model();baseline.load_state_dict(initial['model']);baseline.eval();models['pilot']=baseline
    initial_score=validation(baseline,val)
    for arm in ['fixed','fresh']:
        torch.manual_seed(83);model=B.Model();model.load_state_dict(initial['model'])
        opt=torch.optim.Adam(model.parameters(),lr=.0003)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00002)
        dest=OUT/arm;dest.mkdir();best=initial_score;history=[];start=time.time()
        torch.save({'model':model.state_dict(),'epoch':0,'validation_negative_elbo':best,'protocol':protocol,'arm':arm},dest/'model.pt')
        for ep in range(EPOCHS):
            y=fixed if arm=='fixed' else B.simulate(2048,82000+ep)['y']
            model.train();total=0
            for ix in torch.randperm(len(y)).split(64):
                loss=B.elbo(model,y[ix],8)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10);opt.step();total+=loss.item()*len(ix)
            sched.step()
            if ep%10==0 or ep==EPOCHS-1:
                model.eval();score=validation(model,val)
                row={'epoch':ep+1,'train_negative_elbo':total/len(y),'validation_negative_elbo':score,'seconds':time.time()-start}
                history.append(row);print(arm,row,flush=True)
                if score<best:
                    best=score;torch.save({'model':model.state_dict(),'epoch':ep+1,'validation_negative_elbo':best,'protocol':protocol,'arm':arm},dest/'model.pt')
                (dest/'history.json').write_text(json.dumps(history,indent=2))
        ck=torch.load(dest/'model.pt',weights_only=False);model.load_state_dict(ck['model']);model.eval();models[arm]=model
    selection={arm:torch.load(OUT/arm/'model.pt',weights_only=False)['validation_negative_elbo'] for arm in ['fixed','fresh']}
    winner=min(selection,key=selection.get)
    (OUT/'selection.json').write_text(json.dumps({'scores':selection,'pilot_score':initial_score,'selected':winner,'test_evaluated':False},indent=2))
    data=B.simulate(1024,81003);truth=data['beta'];predictions={};metrics={}
    rng=np.random.default_rng(84001);boot=rng.integers(0,len(truth),(1000,len(truth)))
    for name,model in models.items():
        p=B.predict(model,data['y']);predictions[name]=p
        error=(p['beta_mean']-truth).square();coverage=((truth>=p['beta_lo90'])&(truth<=p['beta_hi90'])).float()
        curve_cov=coverage.mean(1).numpy()
        metrics[name]={'rmse':error.mean().sqrt().item(),'coverage90':coverage.mean().item(),
            'coverage90_curve_bootstrap_ci':np.quantile(curve_cov[boot].mean(1),[.025,.975]).tolist(),
            'width90':(p['beta_hi90']-p['beta_lo90']).mean().item(),
            'coverage_by_30_days':[coverage[:,i:i+30].mean().item() for i in range(0,120,30)]}
        np.savez_compressed(OUT/(name+'.npz'),**{k:v.numpy() for k,v in p.items()})
    np.savez_compressed(OUT/'test_data.npz',**{k:v.numpy() for k,v in data.items()})
    (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics,indent=2),flush=True)
    fig,axes=plt.subplots(2,3,figsize=(13,7),sharex=True)
    for i,ax in enumerate(axes.flat):
        ax.plot(truth[i],color='black',label='True beta')
        ax.plot(predictions['pilot']['beta_mean'][i],color='tab:orange',ls='--',label='Pilot')
        p=predictions[winner];ax.plot(p['beta_mean'][i],color='tab:blue',label=winner)
        ax.fill_between(np.arange(120),p['beta_lo90'][i],p['beta_hi90'][i],alpha=.25)
        ax.set(title=f'Test curve {i+1}',xlabel='Day',ylabel='Beta')
    axes.flat[0].legend();fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
    rows='\n'.join(f"|{name}|{m['rmse']:.5f}|{m['coverage90']:.2%}|{m['width90']:.5f}|" for name,m in metrics.items())
    (OUT/'REPORT.md').write_text(f'''# Brownian β: continued training against new data

All physical parameters, the prior of the stochastic process, and the posterior structure are fixed, and both arms start from the same first-round weights. Both are trained for another 120 epochs with 2048 curves per epoch, 8 draws per batch, and the same optimizer settings. fixed uses the original training data again; fresh uses newly simulated cases in every epoch. Only the ELBO of the cases is used, without supervision by true values and without widening the intervals afterwards.

Validation scores of the two arms (negative ELBO, smaller is better): {selection}; original model: {initial_score:.3f}. Chosen on the validation set: {winner}. The original weights are a candidate in each arm, and the new test set (seed 81003, 1024 curves) was generated only after the choice. There is only one model seed, and the validation set is still the original one.

|Model|β RMSE|Daily 90% coverage|Mean interval width|
|---|---:|---:|---:|
{rows}

All numbers are paired comparisons on the same new test set and cannot be subtracted directly from the first-round numbers on another test set. metrics.json contains bootstrap intervals of the coverage that resample whole curves, and the coverage for each block of 30 days. The figure shows the first 6 curves, fixed in advance.

This comparison examines the effect of longer training and of more varied training data; it does not prove that one factor is the only cause of the low coverage. Both arms use 8 draws instead of the 4 of the first round, so the difference from the first round cannot be attributed to the number of epochs alone. Particle smoothers and exact posteriors have still not been compared, and numerical discretization error and model misspecification have not been tested.
''')

if __name__=='__main__':main()

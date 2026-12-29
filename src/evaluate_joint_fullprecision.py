"""Validation-only selection then one fresh paired test; never fits on test truth."""
import json,hashlib
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import brownian_joint_conditional as J
import brownian_joint_fullprecision as C
from evaluate_brownian_joint_upgrade import metrics

@torch.no_grad()
def main():
 torch.set_num_threads(1);root=Path('results_brownian/joint_fullprecision_20261013')
 if (root/'metrics.json').exists():raise FileExistsError('Evaluation already completed')
 paths={'original':Path('results_brownian/joint_conditional_20261013/conditional/model.pt'),'continued':root/'continued/model.pt','fullprecision':root/'fullprecision/model.pt'}
 models={};scores={};hashes={};yv=J.J.simulate(512,1120001)['y']
 for name,path in paths.items():
  if name!='original':assert (path.parent/'selection.json').exists()
  backend=C if name=='fullprecision' else J
  m=backend.Model();m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval();models[name]=m
  hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
  with torch.random.fork_rng():
   torch.manual_seed(1120003);scores[name]=sum(backend.objective(m,b,256).item()*len(b) for b in yv.split(16))/len(yv)
 # Counts-only numerical checks before any test truths are generated.
 small=yv[:16];p128=C.predict(models['fullprecision'],small,128);p256=C.predict(models['fullprecision'],small,256)
 numerical={'marginal_max_relative_change_128_256':max(float(((p128[k]-p256[k]).abs()/p256[k].abs().clamp_min(1e-8)).max()) for k in ['beta_mean','beta_lo90','beta_hi90'])}
 assert numerical['marginal_max_relative_change_128_256']<.005,numerical
 (root/'numerical_validation.json').write_text(json.dumps(numerical,indent=2))
 winner=min(scores,key=scores.get)
 selection={'winner':winner,'scores':scores,'hashes':hashes,'test_generated':False,'test_seed':1130001,'size':2048}
 (root/'final_selection.json').write_text(json.dumps(selection,indent=2));print('selection',selection,flush=True)
 data=J.J.simulate(2048,1130001);boot=np.random.default_rng(1130002).integers(0,2048,(1000,2048));results={};pred={}
 for name,m in models.items():
  backend=C if name=='fullprecision' else J
  p=backend.predict(m,data['y']);pred[name]=p;results[name]=metrics(data,p,boot)
  np.savez_compressed(root/(name+'_predictions.npz'),**{k:v.numpy() for k,v in p.items()});print(name,results[name],flush=True)
 results['paired_changes']={}
 for name in ['continued','fullprecision']:
  rr={}
  for par in ['alpha','beta']:
   old=((pred['original'][par+'_mean']-data[par])**2).reshape(2048,-1).mean(1).numpy()
   new=((pred[name][par+'_mean']-data[par])**2).reshape(2048,-1).mean(1).numpy()
   d=np.sqrt(new[boot].mean(1))-np.sqrt(old[boot].mean(1))
   rr[par]={'rmse_change95_ci':np.quantile(d,[.025,.975]).tolist()}
  results['paired_changes'][name]=rr
 (root/'metrics.json').write_text(json.dumps(results,indent=2));np.savez_compressed(root/'test_data.npz',**{k:data[k].numpy() for k in ['y','alpha','beta']})
 selection['test_generated']=True;(root/'evaluation_record.json').write_text(json.dumps(selection,indent=2))
 fig,axs=plt.subplots(2,3,figsize=(13,8));fig.subplots_adjust(top=.87,hspace=.42)
 for ax,name in zip(axs[0],paths):
  a=data['alpha'].numpy();ax.scatter(a,pred[name]['alpha_mean'],s=4,alpha=.15,color='#168b97');ax.plot([a.min(),a.max()],[a.min(),a.max()],'k--');r=results[name]['alpha']
  ax.set(title=f'{name}: alpha RMSE {r["rmse"]:.4f}\n90% coverage {r["coverage90"]:.1%}',xlabel='True alpha',ylabel='Estimated alpha')
 for i,ax in enumerate(axs[1]):
  ax.plot(data['beta'][i],color='black',label='Truth');ax.plot(pred['original']['beta_mean'][i],color='#b85c1b',ls='--',label='Original VAE')
  p=pred[winner];ax.plot(p['beta_mean'][i],color='#168b97',label=f'Selected: {winner}');ax.fill_between(np.arange(120),p['beta_lo90'][i],p['beta_hi90'][i],alpha=.2,color='#168b97');ax.set(title=f'Fixed test case {i+1}',xlabel='Day',ylabel='Beta(t)')
 axs[1,0].legend(fontsize=8);fig.suptitle('Full joint precision: 2,048 new held-out epidemics',weight='bold',fontsize=16);fig.savefig(root/'comparison.png',dpi=160);plt.close(fig)
 rows=[]
 for name in paths:
  for par in ['alpha','beta']:
   r=results[name][par];rows.append(f'|{name}|{par}|{r["rmse"]:.5f}|{r["coverage90"]:.2%}|{r["mean_interval_width"]:.5f}|{r["interval_score90"]:.5f}|')
 report="""# Original VAE: correction with a full joint precision matrix

This round changes the posterior structure of the single-pass VAE itself and uses no importance sampling or MCMC correction after the prediction. A new network on the cases returns a 121-dimensional lower triangular matrix B with positive diagonal, L_new=L_old B. The precision matrix stays positive definite, and the covariance between α and the whole path of β can be corrected beyond the original low-rank parameterization. B starts from the identity, so the initial output equals that of the original model. The existing nonlinear posterior transformation, the generative model, the priors, the case noise, and the ordinary ELBO of the observations are unchanged.

Both training arms start from the same current model: 100 epochs, 1024 new case series per epoch, 32 likelihood draws. continued trains the original structure further; fullprecision is the new structure. Both have the same amount of data and the same number of ELBO training steps; the new structure needs extra matrix computations in each step, for wall-clock times see history.json. No true parameters, reference posteriors, calibration with labels, or optimization at prediction time.

Training seeds 1110000–1110099, validation seed 1120001. Each arm chooses its weights by the validation ELBO; the choice between the arms and the hashes were then frozen with 256 validation draws, and only afterwards were the 2048 new test outbreaks with seed 1130001 generated. The true parameters are used only in the final evaluation. A prediction is still one forward pass of the network plus deterministic integration for the quantiles.

|Version|Parameter|RMSE↓|90% interval coverage|Mean interval width|Interval score↓|
|---|---|---:|---:|---:|---:|
"""+'\n'.join(rows)+f"\n\nValidation negative ELBO: {scores}; selected: **{winner}**. Check of the numerical integration: {numerical}. One training seed, simulations with the same mechanism; the bootstrap of the coverage resamples whole outbreaks, and for β it is marginal coverage by day. These results must not be presented as the same prediction method as the earlier ones with extra importance sampling.\n"
 (root/'REPORT.md').write_text(report)
if __name__=='__main__':main()

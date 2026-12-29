"""Validation-only selection then one fresh paired test; never fits on test truth."""
import json,hashlib
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import brownian_joint_curved as J
import brownian_joint_conditional as C
from evaluate_brownian_joint_upgrade import metrics

@torch.no_grad()
def main():
 torch.set_num_threads(1);root=Path('results_brownian/joint_conditional_20261013')
 if (root/'metrics.json').exists():raise FileExistsError('Evaluation already completed')
 paths={'original':Path('results_brownian/joint_end_to_end_20261012/joint/model.pt'),'continued':root/'continued/model.pt','conditional':root/'conditional/model.pt'}
 models={};scores={};hashes={};yv=J.simulate(512,720001)['y']
 for name,path in paths.items():
  if name!='original':assert (path.parent/'selection.json').exists()
  backend=C if name=='conditional' else J
  m=backend.Model();m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval();models[name]=m
  hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
  with torch.random.fork_rng():
   torch.manual_seed(720003);scores[name]=sum(backend.objective(m,b,256).item()*len(b) for b in yv.split(16))/len(yv)
 # Counts-only numerical checks before any test truths are generated.
 small=yv[:16];p128=C.predict(models['conditional'],small,128);p256=C.predict(models['conditional'],small,256)
 numerical={'marginal_max_relative_change_128_256':max(float(((p128[k]-p256[k]).abs()/p256[k].abs().clamp_min(1e-8)).max()) for k in ['beta_mean','beta_lo90','beta_hi90'])}
 assert numerical['marginal_max_relative_change_128_256']<.005,numerical
 (root/'numerical_validation.json').write_text(json.dumps(numerical,indent=2))
 winner=min(scores,key=scores.get)
 selection={'winner':winner,'scores':scores,'hashes':hashes,'test_generated':False,'test_seed':730001,'size':2048}
 (root/'final_selection.json').write_text(json.dumps(selection,indent=2));print('selection',selection,flush=True)
 data=J.simulate(2048,730001);boot=np.random.default_rng(730002).integers(0,2048,(1000,2048));results={};pred={}
 for name,m in models.items():
  backend=C if name=='conditional' else J
  p=backend.predict(m,data['y']);pred[name]=p;results[name]=metrics(data,p,boot)
  np.savez_compressed(root/(name+'_predictions.npz'),**{k:v.numpy() for k,v in p.items()});print(name,results[name],flush=True)
 results['paired_changes']={}
 for name in ['continued','conditional']:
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
 axs[1,0].legend(fontsize=8);fig.suptitle('Alpha-dependent uncertainty: 2,048 new held-out epidemics',weight='bold',fontsize=16);fig.savefig(root/'comparison.png',dpi=160);plt.close(fig)
 rows=[]
 for name in paths:
  for par in ['alpha','beta']:
   r=results[name][par];rows.append(f'|{name}|{par}|{r["rmse"]:.5f}|{r["coverage90"]:.2%}|{r["mean_interval_width"]:.5f}|{r["interval_score90"]:.5f}|')
 report="""# β(t) and unknown α: conditional covariance that changes with α

The new posterior keeps the quadratic α–β relation of the mean and lets the remaining uncertainty of the log β path, given α, change with α. With z the standardized α, the conditional residual of each day is multiplied by exp(s_t(y) tanh(z)); s_t is returned by a network from the observed cases and limited to ±0.5. The transformation is invertible and its Jacobian is computed; the new term of the KL uses Gaussian quadrature with 32 points and was checked by independent Monte Carlo and quadrature with 128 points. The transmission model, the priors, the case noise, the ELBO weights, and the interval quantiles are unchanged.

## Fair comparison

original is the default jointly trained model of the previous round; continued trains the original structure further; conditional is the new posterior. Both training arms have the same budget: 120 epochs, 1024 newly simulated case series per epoch, 32 likelihood draws, trained end to end. Training seeds 710000–710119, validation seed 720001. The input is the cases only: no true parameters, hidden states, noise-free means, reference posterior as teacher, or interval calibration. No outbreak is optimized separately, and inference is still retrospective on the whole case series.

The checkpoint of each arm is chosen by the ELBO on the validation cases, then the final version by the validation objective with 256 draws; the 2048 new test outbreaks with seed 730001 were generated only after the hashes had been locked. The true values are used only for the evaluation and the figures.

## Same new test set

|Version|Parameter|RMSE↓|90% interval coverage|Mean interval width|Interval score↓|
|---|---|---:|---:|---:|---:|
"""+'\n'.join(rows)+f"\n\nValidation negative ELBO: {scores}; selected: **{winner}**.\n\nCheck of the numerical integration: {numerical}. The bootstrap of the coverage resamples whole outbreaks; for β it is marginal coverage by day, not simultaneous coverage. For confidence intervals of the paired RMSE changes, see metrics.json. Results from one training seed and simulations with the same mechanism do not directly represent performance on real epidemics. The figure always shows the first 3 test outbreaks.\n"
 (root/'REPORT.md').write_text(report)
if __name__=='__main__':main()

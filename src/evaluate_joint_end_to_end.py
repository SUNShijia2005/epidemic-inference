"""Validation-only selection then one fresh paired test; never fits on test truth."""
import json,hashlib
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import brownian_joint_curved as J
from evaluate_brownian_joint_upgrade import metrics

@torch.no_grad()
def main():
 torch.set_num_threads(1);root=Path('results_brownian/joint_end_to_end_20261012')
 if (root/'metrics.json').exists():raise FileExistsError('Evaluation already completed')
 paths={'original':Path('results_brownian/joint_alpha_curved/model.pt'),'heads':root/'heads/model.pt','joint':root/'joint/model.pt'}
 models={};scores={};hashes={};yv=J.simulate(512,620001)['y']
 for name,path in paths.items():
  if name!='original':assert (path.parent/'selection.json').exists()
  m=J.Model();m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval();models[name]=m
  hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
  with torch.random.fork_rng():
   torch.manual_seed(620003);scores[name]=sum(J.objective(m,b,256).item()*len(b) for b in yv.split(16))/len(yv)
 winner=min(scores,key=scores.get)
 selection={'winner':winner,'scores':scores,'hashes':hashes,'test_generated':False,'test_seed':630001,'size':2048}
 (root/'final_selection.json').write_text(json.dumps(selection,indent=2));print('selection',selection,flush=True)
 data=J.simulate(2048,630001);boot=np.random.default_rng(630002).integers(0,2048,(1000,2048));results={};pred={}
 for name,m in models.items():
  p=J.predict(m,data['y']);pred[name]=p;results[name]=metrics(data,p,boot)
  np.savez_compressed(root/(name+'_predictions.npz'),**{k:v.numpy() for k,v in p.items()});print(name,results[name],flush=True)
 results['paired_changes']={}
 for name in ['heads','joint']:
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
 axs[1,0].legend(fontsize=8);fig.suptitle('Counts-only joint encoder training: 2,048 new held-out epidemics',weight='bold',fontsize=16);fig.savefig(root/'comparison.png',dpi=160);plt.close(fig)
 rows=[]
 for name in paths:
  for par in ['alpha','beta']:
   r=results[name][par];rows.append(f'|{name}|{par}|{r["rmse"]:.5f}|{r["coverage90"]:.2%}|{r["mean_interval_width"]:.5f}|{r["interval_score90"]:.5f}|')
 report='''# β(t) and unknown α: joint training of the encoder

This round changes the training of the VAE itself. The two earlier encoder layers of the original model had always been frozen, with the gradient cut explicitly in the forward pass. A switch joint_training, off by default, now lets gradients pass through these two layers, which are trained jointly with a smaller learning rate. The prediction and the posterior family are unchanged; old checkpoints behave as before.

## Fair comparison and separation of information

original is the frozen existing model; heads trains the same model further with the earlier layers frozen; joint also trains the earlier encoder layers. Both training arms start from the same weights and use the same new cases and random seeds, 1024 series per epoch, 80 epochs, 32 likelihood draws; the generative model, the priors, the ordinary ELBO, and the interval quantiles are unchanged. The input is 120 days of observed cases only: no true α/β, hidden states, noise-free case means, numerical posteriors, or calibration with the truth. No outbreak is optimized separately.

New training seeds 610000–610079; validation seed 620001. The checkpoint of each arm is chosen by the validation ELBO (including epoch 0), then one of the three by the validation ELBO with 256 draws; the 2048 case series with test seed 630001 were generated only after the hashes had been frozen. The true values are used only in this script, for evaluation and figures.

## New test set

|Version|Parameter|RMSE↓|90% interval coverage|Mean interval width|Interval score↓|
|---|---|---:|---:|---:|---:|
'''+ '\n'.join(rows)+f'\n\nValidation negative ELBO: {scores}. Chosen on the validation set: **{winner}**.\n\nThe bootstrap of the coverage resamples whole outbreaks; for β it is marginal coverage by day, not simultaneous coverage of the whole path. For confidence intervals of the paired RMSE changes and the coverage by period, see metrics.json. There is only one training seed and the simulations use the same mechanism as the training, so no performance on real epidemics can be claimed. The figure always shows the first 3 test β curves.\n'
 (root/'REPORT.md').write_text(report)
if __name__=='__main__':main()

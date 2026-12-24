"""Counts-only checkpoint selection then untouched test evaluation."""
import json,hashlib
import numpy as np
import torch
import brownian_joint_attention as A
import brownian_joint_conditional as C
import brownian_joint_iwae as I
from train_joint_iwae import ROOT,SOURCE
from evaluate_brownian_joint_upgrade import metrics
@torch.no_grad()
def main():
 torch.set_num_threads(1);models={};scores={};hashes={};diagnostics={};yv=C.J.simulate(512,1420001)['y']
 for name,path in [('current',SOURCE),('ordinary',ROOT/'ordinary/model.pt'),('iwae',ROOT/'iwae/model.pt'),('wake',ROOT/'wake/model.pt')]:
  if name!='current':assert (path.parent/'complete.json').exists()
  ck=torch.load(path,weights_only=False);m=A.Model();m.load_state_dict(ck['model']);m.eval();models[name]=m
  scores[name],ess=I.validation(m,yv,512);hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest();diagnostics[name]={'median_ess':ess.median().item(),'p10_ess':torch.quantile(ess,.1).item(),'min_ess':ess.min().item()}
 selection={'validation_scores':scores,'winner':min(scores,key=scores.get),'hashes':hashes,'importance_diagnostics_training_validation_only':diagnostics,'test_generated':False,'test_seed':1430001,'test_size':2048}
 (ROOT/'selection.json').write_text(json.dumps(selection,indent=2));print(selection,flush=True)
 data=C.J.simulate(2048,1430001);boot=np.random.default_rng(1430002).integers(0,2048,(1000,2048));results={};predictions={}
 for name,m in models.items():
  p=C.predict(m,data['y']);predictions[name]=p;results[name]=metrics(data,p,boot);print(name,results[name],flush=True)
  np.savez_compressed(ROOT/(name+'_predictions.npz'),**{k:v.numpy() for k,v in p.items()})
 paired={}
 for candidate,baseline in [('ordinary','current'),('iwae','current'),('iwae','ordinary'),('wake','current'),('wake','ordinary'),('wake','iwae')]:
  entry={}
  for par in ['alpha','beta']:
   errors=[];coverage=[];scores_case=[]
   for n in [candidate,baseline]:
    truth=data[par];p=predictions[n];lo=p[par+'_lo90'];hi=p[par+'_hi90']
    errors.append((p[par+'_mean']-truth).square().reshape(2048,-1).mean(1).numpy())
    coverage.append(((truth>=lo)&(truth<=hi)).float().reshape(2048,-1).mean(1).numpy())
    scores_case.append((hi-lo+20*(lo-truth).clamp_min(0)+20*(truth-hi).clamp_min(0)).reshape(2048,-1).mean(1).numpy())
   delta=np.sqrt(errors[0][boot].mean(1))-np.sqrt(errors[1][boot].mean(1))
   entry[par]={'rmse_delta':results[candidate][par]['rmse']-results[baseline][par]['rmse'],'rmse_paired95_ci':np.quantile(delta,[.025,.975]).tolist(),'coverage_delta':float((coverage[0]-coverage[1]).mean()),'coverage_paired95_ci':np.quantile((coverage[0]-coverage[1])[boot].mean(1),[.025,.975]).tolist(),'interval_score_delta':float((scores_case[0]-scores_case[1]).mean()),'interval_score_paired95_ci':np.quantile((scores_case[0]-scores_case[1])[boot].mean(1),[.025,.975]).tolist()}
  paired[candidate+'_minus_'+baseline]=entry
 (ROOT/'paired_comparisons.json').write_text(json.dumps(paired,indent=2));(ROOT/'metrics.json').write_text(json.dumps(results,indent=2))
 np.savez_compressed(ROOT/'test_data.npz',**{k:v.numpy() for k,v in data.items()});(ROOT/'evaluation_record.json').write_text(json.dumps({**selection,'test_generated':True},indent=2))
 rows=[]
 for name in models:
  for par in ['alpha','beta']:
   r=results[name][par];rows.append(f'|{name}|{par}|{r["rmse"]:.6f}|{r["coverage90"]:.2%}|{r["mean_interval_width"]:.6f}|{r["interval_score90"]:.6f}|')
 report='''# Alternative training objectives for the original VAE

The changes are exclusively in training: either a 64-sample IWAE objective with a doubly reparameterized inference-network gradient, or a 64-sample reweighted wake encoder update. Model architecture, conditional posterior family, SIR decoder, priors and inputs remain unchanged. Prediction is the raw learned VAE posterior in one encoder pass; no importance weighting or local optimization occurs at prediction. This experiment does not reuse the earlier post-hoc importance-correction results.

All three training arms begin with the current attention VAE and train on the same 81,920 fresh simulated case series (80 epochs × 1024), with 1280 updates of 64 cases and 64 likelihood draws per case. ELBO uses analytic KL with antithetic likelihood draws; IWAE uses independent samples. A third arm uses a 64-sample reweighted wake update of the same encoder: proposals and self-normalized likelihood/prior weights are held fixed while differentiating log q. This is a finite-sample biased approximation to an inclusive posterior KL gradient, with no external teacher. The wake arm was declared and started before any test data were generated. New objective density calculations add overhead, so the likelihood budget rather than exact wall time is matched. No parameter truths, external posterior teacher or calibration enter training or checkpoint selection. Common validation IWAE selects each arm including initialization; final 512-sample validation selection precedes test generation. True parameters enter only the test metrics.

Checks: flow density against forward Jacobian and an independent inverse-density implementation; finite model gradients; analytic Gaussian Monte Carlo agreement between standard and DReG gradient expectations. Source: [Tucker et al., Doubly Reparameterized Gradient Estimators](https://research.google/pubs/doubly-reparameterized-gradient-estimators-for-monte-carlo-objectives/).

|Model|Parameter|RMSE|90% coverage|Mean interval width|Interval score (lower is better)|
|---|---|---:|---:|---:|---:|
'''+ '\n'.join(rows)+f'\n\nValidation: {scores}; selected: {selection["winner"]}. Test: 2048 fresh epidemics, seed 1430001. Beta coverage is pointwise, not simultaneous trajectory coverage. Paired uncertainty intervals are saved in paired_comparisons.json. A single training seed does not establish robustness across training runs.\n'
 (ROOT/'REPORT.md').write_text(report)
if __name__=='__main__':main()

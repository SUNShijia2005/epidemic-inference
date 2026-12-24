"""Frozen validation selection; alpha point recovery is the stated test target."""
import json,hashlib
import numpy as np,torch
import brownian_joint_attention as A
import brownian_joint_conditional as C
from train_alpha_priority import ROOT,SOURCE,validate
from evaluate_brownian_joint_upgrade import metrics
@torch.no_grad()
def main():
 torch.set_num_threads(1);models={};scores={};hashes={};yv=C.J.simulate(512,1520001)['y']
 for name,path in [('current',SOURCE),('ordinary',ROOT/'ordinary/model.pt'),('priority',ROOT/'priority/model.pt')]:
  if name!='current':assert (path.parent/'complete.json').exists()
  m=A.Model();m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval();models[name]=m;scores[name]=validate(m,yv,512);hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
 selection={'scores':scores,'winner':min(scores,key=scores.get),'hashes':hashes,'test_generated':False,'test_seed':1530001,'test_size':2048,'deployment_gate':'only validation winner can be promoted; alpha RMSE paired 95% CI must be negative vs current and neither alpha nor beta interval score may worsen; otherwise keep current'}
 (ROOT/'selection.json').write_text(json.dumps(selection,indent=2));print(selection,flush=True)
 data=C.J.simulate(2048,1530001);boot=np.random.default_rng(1530002).integers(0,2048,(1000,2048));results={};predictions={}
 for name,m in models.items():
  p=C.predict(m,data['y']);predictions[name]=p;results[name]=metrics(data,p,boot)
  truth=data['alpha'].numpy();est=p['alpha_mean'].numpy();results[name]['alpha']['regression_slope']=float(np.polyfit(truth,est,1)[0]);results[name]['alpha']['prediction_sd']=float(est.std())
  print(name,results[name],flush=True);np.savez_compressed(ROOT/(name+'_predictions.npz'),**{k:v.numpy() for k,v in p.items()})
 paired={}
 for candidate,baseline in [('ordinary','current'),('priority','current'),('priority','ordinary')]:
  entry={}
  for par in ['alpha','beta']:
   errors=[(predictions[n][par+'_mean']-data[par]).square().reshape(2048,-1).mean(1).numpy() for n in [candidate,baseline]]
   delta=np.sqrt(errors[0][boot].mean(1))-np.sqrt(errors[1][boot].mean(1))
   entry[par]={'rmse_delta':results[candidate][par]['rmse']-results[baseline][par]['rmse'],'paired95_ci':np.quantile(delta,[.025,.975]).tolist()}
  paired[candidate+'_minus_'+baseline]=entry
 (ROOT/'paired_comparisons.json').write_text(json.dumps(paired,indent=2));(ROOT/'metrics.json').write_text(json.dumps(results,indent=2));np.savez_compressed(ROOT/'test_data.npz',**{k:v.numpy() for k,v in data.items()})
 winner=selection['winner'];promote=winner!='current' and paired[winner+'_minus_current']['alpha']['paired95_ci'][1]<0 and all(results[winner][p]['interval_score90']<=results['current'][p]['interval_score90'] for p in ['alpha','beta'])
 decision={'winner':winner,'promote':bool(promote),'prior_mean_alpha_rmse':float((data['alpha']-np.exp(np.log(.2)+.5*.2**2)).square().mean().sqrt()),'reason':'predeclared test gate; no replacement by another arm after test'}
 (ROOT/'decision.json').write_text(json.dumps(decision,indent=2));(ROOT/'evaluation_record.json').write_text(json.dumps({**selection,'test_generated':True},indent=2))
 rows=[]
 for n in models:
  r=results[n];rows.append(f'|{n}|{r["alpha"]["rmse"]:.6f}|{r["alpha"]["correlation"]:.3f}|{r["alpha"]["coverage90"]:.2%}|{r["beta"]["rmse"]:.6f}|{r["beta"]["coverage90"]:.2%}|')
 report='''# Alpha-priority training with unchanged alpha values

Alpha remains lognormal with log mean log(0.2) and log SD 0.2. All beta priors, decoder settings, observation model, encoder architecture and raw single-forward prediction remain unchanged. Training uses only observed simulated counts, no parameter labels, reference posterior teacher, calibration, or test-time correction.

The candidate adds four times the alpha marginal wake cross-entropy to joint wake training, using the same self-generated joint samples and detached likelihood/prior/proposal weights. Its ideal objective is joint posterior KL plus four times alpha marginal KL, both minimized by the exact posterior, but finite-sample self-normalized weights are biased and finite network capacity can create trade-offs. This is a targeted hypothesis, not a proven diagnosis that 120 beta coordinates necessarily overwhelm alpha.

Both arms start from the current wake checkpoint and train on 61,440 new simulations, with 960 updates, 64 cases per update and 128 likelihood draws per case. Identical learning-rate schedules and simulation seeds. Validation includes initialization, then a common 512-draw validation comparison freezes selection before generating 2048 new tests. The deployment gate was stated before test generation and requires a paired alpha RMSE improvement plus no worsening of alpha/beta interval scores. It does not permit selecting a different arm after seeing test truth.

|Model|Alpha RMSE|Alpha r|Alpha coverage90|Beta RMSE|Beta pointwise coverage90|
|---|---:|---:|---:|---:|---:|
'''+ '\n'.join(rows)+f'\n\nSelection: {scores}; winner {winner}; deployment gate passed: {promote}.\n\nPaired RMSE change confidence intervals are in paired_comparisons.json. Current prior-only alpha mean RMSE: {decision["prior_mean_alpha_rmse"]:.6f}. Single training seed.\n'
 (ROOT/'REPORT.md').write_text(report);print(decision,flush=True)
if __name__=='__main__':main()

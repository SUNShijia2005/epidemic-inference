"""Freeze counts-only selection before evaluating unseen parameter truths."""
import json,hashlib
import numpy as np
import torch
import brownian_joint_conditional as C
import brownian_joint_attention as A
from train_joint_attention import ROOT,SOURCE,validation
from evaluate_brownian_joint_upgrade import metrics
@torch.no_grad()
def main():
 torch.set_num_threads(1);models={};scores={};hashes={}
 yv=C.J.simulate(512,1320001)['y']
 for name,path in [('current',SOURCE),('ordinary',ROOT/'ordinary/model.pt'),('attention',ROOT/'attention/model.pt')]:
  if name!='current':assert (path.parent/'complete.json').exists()
  ck=torch.load(path,weights_only=False);m=A.Model() if name=='attention' else C.Model();m.load_state_dict(ck['model']);m.eval()
  models[name]=m;scores[name]=validation(m,yv,512);hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
 selection={'validation_scores':scores,'winner':min(scores,key=scores.get),'hashes':hashes,'test_generated':False,'test_seed':1330001,'test_size':1024}
 (ROOT/'selection.json').write_text(json.dumps(selection,indent=2));print(selection,flush=True)
 data=C.J.simulate(1024,1330001);boot=np.random.default_rng(1330002).integers(0,1024,(1000,1024));results={};predictions={}
 for name,m in models.items():
  p=C.predict(m,data['y']);predictions[name]=p;results[name]=metrics(data,p,boot);print(name,results[name],flush=True)
  np.savez_compressed(ROOT/(name+'_predictions.npz'),**{k:v.numpy() for k,v in p.items()})
 paired={}
 for candidate,baseline in [('ordinary','current'),('attention','current'),('attention','ordinary')]:
  entry={}
  for par in ['alpha','beta']:
   errors=[(predictions[n][par+'_mean']-data[par]).square().reshape(1024,-1).mean(1).numpy() for n in [candidate,baseline]]
   delta=np.sqrt(errors[0][boot].mean(1))-np.sqrt(errors[1][boot].mean(1))
   entry[par]={'rmse_delta':results[candidate][par]['rmse']-results[baseline][par]['rmse'],'paired_bootstrap95_ci':np.quantile(delta,[.025,.975]).tolist()}
  paired[candidate+'_minus_'+baseline]=entry
 (ROOT/'paired_comparisons.json').write_text(json.dumps(paired,indent=2));(ROOT/'metrics.json').write_text(json.dumps(results,indent=2))
 np.savez_compressed(ROOT/'test_data.npz',**{k:v.numpy() for k,v in data.items()})
 (ROOT/'evaluation_record.json').write_text(json.dumps({**selection,'test_generated':True},indent=2))
 rows=[]
 for name in models:
  for par in ['alpha','beta']:
   r=results[name][par];rows.append(f'|{name}|{par}|{r["rmse"]:.6f}|{r["coverage90"]:.2%}|{r["interval_score90"]:.6f}|')
 report='''# Content-dependent temporal attention experiment

The existing encoder already uses full-series dense features, pooled temporal features, and normalization over time. This experiment does not assume that the old VAE sees only local days. It adds four-head attention over the existing 120 daily feature vectors, before beta outputs and alpha pooling, to test whether content-dependent date-to-date interaction helps. Zero-initialized output projection preserves the exact original predictions at initialization. The generative SIR model, priors, posterior family and objective are unchanged.

Both arms start from the latest continued conditional VAE and receive 60 epochs of 1024 fresh simulated case series, identical simulation and likelihood-draw seeds, and 960 ELBO updates of 64 cases/32 draws. Existing weights use the same learning rate; new attention weights receive 1e-4. Counts-only validation includes initialization. Final 512-draw validation selection is frozen before generating 1024 new test cases. Truth is used only for evaluation. No labels, teacher, calibration or prediction-time optimization. Attention costs additional compute, so update counts rather than wall time are matched.

|Model|Parameter|RMSE|90% coverage|Interval score|
|---|---|---:|---:|---:|
'''+ '\n'.join(rows)+f'\n\nValidation scores: {scores}. Selected: {selection["winner"]}.\n\nSingle training seed; beta coverage is pointwise, not simultaneous trajectory coverage. Paired bootstrap intervals are in paired_comparisons.json. No broad claim of superiority is justified by a small single experiment.\n'
 (ROOT/'REPORT.md').write_text(report)
if __name__=='__main__':main()

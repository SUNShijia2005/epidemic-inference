"""Freeze validation-only selection, then evaluate new cases; no plots."""
import json,hashlib
from pathlib import Path
import torch,numpy as np
import brownian_joint_conditional as C
from train_refinement_balanced import ROOT,SOURCE,validation
from evaluate_brownian_joint_upgrade import metrics
@torch.no_grad()
def main():
 torch.set_num_threads(1);models={};scores={};hashes={};yv=C.J.simulate(512,1220001)['y']
 for name,path in [('current',SOURCE),('ordinary',ROOT/'ordinary/model.pt'),('refined',ROOT/'refined/model.pt')]:
  if name!='current':assert (path.parent/'complete.json').exists()
  m=C.Model();m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval();models[name]=m;scores[name]=validation(m,yv,512);hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
 winner=min(scores,key=scores.get);selection={'scores':scores,'winner':winner,'hashes':hashes,'test_generated':False,'test_seed':1230001,'test_size':1024};(ROOT/'selection.json').write_text(json.dumps(selection,indent=2));print(selection,flush=True)
 data=C.J.simulate(1024,1230001);boot=np.random.default_rng(1230002).integers(0,1024,(500,1024));results={};predictions={}
 for name,m in models.items():
  p=C.predict(m,data['y']);predictions[name]=p;results[name]=metrics(data,p,boot);print(name,results[name],flush=True)
  np.savez_compressed(ROOT/(name+'_predictions.npz'),**{k:v.numpy() for k,v in p.items()})
 paired={}
 for candidate,baseline in [('ordinary','current'),('refined','current'),('refined','ordinary')]:
  entry={}
  for par in ['alpha','beta']:
   errors=[(predictions[n][par+'_mean']-data[par]).square().reshape(1024,-1).mean(1).numpy() for n in [candidate,baseline]]
   delta=np.sqrt(errors[0][boot].mean(1))-np.sqrt(errors[1][boot].mean(1))
   entry[par]={'rmse_delta':results[candidate][par]['rmse']-results[baseline][par]['rmse'],'paired_bootstrap95_ci':np.quantile(delta,[.025,.975]).tolist()}
  paired[candidate+'_minus_'+baseline]=entry
 (ROOT/'paired_comparisons.json').write_text(json.dumps(paired,indent=2))
 np.savez_compressed(ROOT/'test_data.npz',**{k:v.numpy() for k,v in data.items()})
 (ROOT/'evaluation_record.json').write_text(json.dumps({**selection,'test_generated':True},indent=2))
 (ROOT/'metrics.json').write_text(json.dumps(results,indent=2))
 rows=[]
 for name in models:
  for par in ['alpha','beta']:
   r=results[name][par];rows.append(f'|{name}|{par}|{r["rmse"]:.5f}|{r["coverage90"]:.2%}|{r["interval_score90"]:.5f}|')
 text='''# Deeper refinement with bounded auxiliary gradients

1024 fresh training cases, 512 validation cases, 1024 fresh test cases. Refined:16 batches of64 cases, each adapted for256 counts-only ELBO steps; an independent512-draw paired counts check accepts a target only if its ELBO improves. Targets are cached and the student receives512 updates. Distillation gradients are capped at25% of ELBO gradient norm, with coefficient at most0.05. Ordinary:4608 ELBO updates on the identical1024-case pool. Both use4608 ELBO forward/backward updates of64 cases and32 draws, but refined adds gating and density-gradient overhead. Timings are recorded. Same architecture, decoder and priors; no true parameter labels or external posterior samples. Cached targets come solely from counts optimization. This is a fixed small experiment, not an exhaustive search.

Prediction remains one encoder forward pass. Checkpoints include unchanged initialization and are selected by validation counts only. A512-draw final validation comparison is frozen before the new test is generated. Test parameter truths are used only for metrics. No calibration or plots.

|Version|Parameter|RMSE|90% coverage|Interval score|
|---|---|---:|---:|---:|
'''+ '\n'.join(rows)+f'\n\nValidation scores: {scores}; selected: {winner}. Single training seed and a small experiment; no claim of overall optimality.\n'
 (ROOT/'REPORT.md').write_text(text)
if __name__=='__main__':main()

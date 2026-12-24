"""Freeze validation-only selection, then evaluate new cases; no plots."""
import json,hashlib
from pathlib import Path
import torch,numpy as np
import brownian_joint_conditional as C
from train_refinement_pilot import ROOT,SOURCE,validation
from evaluate_brownian_joint_upgrade import metrics
@torch.no_grad()
def main():
 torch.set_num_threads(1);models={};scores={};hashes={};yv=C.J.simulate(256,920001)['y']
 for name,path in [('current',SOURCE),('ordinary',ROOT/'ordinary/model.pt'),('refined',ROOT/'refined/model.pt')]:
  if name!='current':assert (path.parent/'complete.json').exists()
  m=C.Model();m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval();models[name]=m;scores[name]=validation(m,yv,512);hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
 winner=min(scores,key=scores.get);selection={'scores':scores,'winner':winner,'hashes':hashes,'test_generated':False,'test_seed':930001,'test_size':1024};(ROOT/'selection.json').write_text(json.dumps(selection,indent=2));print(selection,flush=True)
 data=C.J.simulate(1024,930001);boot=np.random.default_rng(930002).integers(0,1024,(500,1024));results={}
 for name,m in models.items():
  p=C.predict(m,data['y']);results[name]=metrics(data,p,boot);print(name,results[name],flush=True)
 (ROOT/'metrics.json').write_text(json.dumps(results,indent=2))
 rows=[]
 for name in models:
  for par in ['alpha','beta']:
   r=results[name][par];rows.append(f'|{name}|{par}|{r["rmse"]:.5f}|{r["coverage90"]:.2%}|{r["interval_score90"]:.5f}|')
 text='''# Counts-only refinement pilot

120 fresh training batches of32 cases (3840 unique epidemics), 256 validation cases, 1024 new test cases. Each refined batch adapts a temporary copy for8 counts-ELBO steps. The encoder then takes one ELBO plus forward-KL distillation step using samples from that adapted copy. No generating parameters or external numerical reference enter training. The ordinary control takes9 ELBO steps on each identical batch. Both have1080 ELBO forward/backward evaluations with32 draws; refined has additional density/copying overhead, so this is matched likelihood-computation budget, not identical wall time. See complete.json for timing. Hyperparameters are a fixed small pilot, not an exhaustive search.

Prediction remains one encoder forward pass. Checkpoints include unchanged initialization and are selected by validation counts only. A512-draw final validation comparison is frozen before the new test is generated. Test parameter truths are used only for metrics. No calibration or plots.

|Version|Parameter|RMSE|90% coverage|Interval score|
|---|---|---:|---:|---:|
'''+ '\n'.join(rows)+f'\n\nValidation scores: {scores}; selected: {winner}. Single training seed and a small experiment; no claim of overall optimality.\n'
 (ROOT/'REPORT.md').write_text(text)
if __name__=='__main__':main()

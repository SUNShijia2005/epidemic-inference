"""Read-only training-gradient audit. Counts only; no model updates."""
import json,hashlib
from pathlib import Path
import numpy as np,torch
import brownian_joint_conditional as C
ROOT=Path('results_brownian/training_signal_audit_20261013');ROOT.mkdir(exist_ok=False)
torch.set_num_threads(1);source=Path('results_brownian/joint_conditional_20261013/conditional/model.pt');digest=hashlib.sha256(source.read_bytes()).hexdigest();m=C.Model();m.load_state_dict(torch.load(source,weights_only=False)['model']);m.eval()
y=C.J.simulate(512,1140001)['y'];params=[(n,p) for n,p in m.named_parameters() if p.requires_grad];rows=[]
for bi,b in enumerate(y.split(64)):
 norms=[];cos=[];saved=[];alpha=[];head=[]
 for repeat in range(8):
  torch.manual_seed(1141000+repeat);m.zero_grad();loss=C.objective(m,b,32);loss.backward()
  g=torch.cat([p.grad.reshape(-1) for n,p in params if p.grad is not None]);saved.append(g.detach().clone());norms.append(float(g.norm()))
  alpha.append(float(torch.cat([p.grad.reshape(-1) for n,p in params if n.startswith('alpha_head.')]).norm()))
 mean=torch.stack(saved).mean(0);noise=np.mean([float((g-mean).square().sum()) for g in saved]);signal=float(mean.square().sum())
 for i in range(0,8,2):cos.append(float(torch.nn.functional.cosine_similarity(saved[i],saved[i+1],dim=0)))
 rows.append({'batch':bi,'median_gradient_norm':float(np.median(norms)),'clip_fraction':float(np.mean(np.array(norms)>10)),'median_clip_multiplier':float(np.median(np.minimum(1,10/np.array(norms)))),'median_independent_gradient_cosine':float(np.median(cos)),'noise_to_mean_squared_norm':noise/signal,'alpha_head_norm':float(np.median(alpha))})
 print(rows[-1],flush=True)
# Independent MC gradient repeats: increase draws on exactly the same counts.
b=y[:64];comparison={}
for draws in [32,256]:
 gs=[];an=[]
 for repeat in range(12):
  torch.manual_seed(1142000+repeat);m.zero_grad();C.objective(m,b,draws).backward()
  gs.append(torch.cat([p.grad.reshape(-1) for n,p in params if p.grad is not None]).detach().clone())
  an.append(torch.cat([p.grad.reshape(-1) for n,p in params if n.startswith('alpha_head.')]).detach().clone())
 def stat(gs):
  mean=torch.stack(gs).mean(0);norm=np.array([float(g.norm()) for g in gs]);return {'median_norm':float(np.median(norm)),'median_clip_multiplier':float(np.median(np.minimum(1,10/norm))),'median_pair_cosine':float(np.median([float(torch.nn.functional.cosine_similarity(gs[i],gs[i+1],dim=0)) for i in range(0,len(gs),2)])),'noise_to_mean_squared_norm':float(torch.stack([(g-mean).square().sum() for g in gs]).mean()/mean.square().sum())}
 comparison[str(draws)]={'all':stat(gs),'alpha_head':stat(an)}
assert hashlib.sha256(source.read_bytes()).hexdigest()==digest
result={'source_sha256':digest,'eight_batches':rows,'draws_comparison_first_batch':comparison,'scope':'512 new count series; gradient Monte Carlo randomness only, not train/test performance; no weight updates; alpha_head clipping multipliers are hypothetical local norms, actual optimizer clips all parameters together'}
(ROOT/'results.json').write_text(json.dumps(result,indent=2));print(comparison,flush=True)

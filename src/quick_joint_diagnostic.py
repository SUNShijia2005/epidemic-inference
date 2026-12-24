"""Fixed-budget 16-case counts-only diagnostic; same posterior family, no deployment."""
import json,hashlib,copy,time
from pathlib import Path
import numpy as np
import torch
import brownian_joint_conditional as C
from audit_joint_inference_20261012 import score
root=Path('results_brownian/quick_diagnostic_20261013');root.mkdir(exist_ok=False)
ref=Path('results_brownian/joint_reference_20261012_fine');path=Path('results_brownian/joint_conditional_20261013/conditional/model.pt')
torch.set_num_threads(1);torch.manual_seed(810)
digest=hashlib.sha256(path.read_bytes()).hexdigest()
y=torch.from_numpy(np.load(ref/'observations.npy')[:16]).double()
m=C.Model().double();m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval()
@torch.no_grad()
def evaluate(model,seeds,draws):
 vals=[]
 for seed in seeds:
  with torch.random.fork_rng():
   torch.manual_seed(seed);vals.append(float(C.objective(model,y,draws)))
 return np.array(vals)
@torch.no_grad()
def alpha_params(model):
 mu,L,_,_=model(y);v=torch.cholesky_inverse(L)[:,120,120]
 return np.stack([(C.ALPHA_M+C.ALPHA_S*mu[:,120]).numpy(),(C.ALPHA_S*v.sqrt()).numpy()])
protocol={'cases':'fixed first 16 of existing seed520001 reference, not newly chosen by performance','steps':1000,'draws':32,'lr':.00002,'optimized':'all encoder parameters, same posterior family; overfit diagnostic on 16 counts series','input':'observed counts only','truth_or_reference_for_optimization':False,'selection':'lowest 512-draw counts ELBO at steps 0,250,500,750,1000','limits':'fixed budget is not proof of global or full convergence; no population coverage claim; production unchanged'}
(root/'protocol.json').write_text(json.dumps(protocol,indent=2))
before=alpha_params(m);base=evaluate(m,range(810100,810108),256);best=evaluate(m,[810001,810002],256).mean();beststate=copy.deepcopy(m.state_dict());beststep=0;history=[{'step':0,'selection_elbo_loss':best}]
opt=torch.optim.Adam(m.parameters(),lr=2e-5);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,1000,eta_min=1e-6);start=time.time()
for step in range(1000):
 loss=C.objective(m,y,32)
 if not torch.isfinite(loss):raise RuntimeError('Nonfinite objective')
 opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),10);opt.step();sched.step()
 if (step+1)%250==0:
  val=evaluate(m,[810001,810002],256).mean();row={'step':step+1,'selection_elbo_loss':val,'seconds':time.time()-start};history.append(row);print(row,flush=True)
  if val<best:best=val;beststep=step+1;beststate=copy.deepcopy(m.state_dict())
m.load_state_dict(beststate);after=alpha_params(m);end=evaluate(m,range(810100,810108),256)
# Freeze all results before reading reference samples. No generating truths are read.
np.savez_compressed(root/'frozen_alpha_outputs.npz',before=before,after=after)
(root/'optimization.json').write_text(json.dumps({'history':history,'best_step':beststep,'paired_mean_elbo_improvement':float((base-end).mean()),'paired_mc_se':float((base-end).std(ddof=1)/8**.5)},indent=2))
assert json.loads((ref/'convergence.json').read_text())['all_passed']
z=np.load(ref/'samples.npz')['w'][:,:,:16,120].astype(float);la=C.ALPHA_M+C.ALPHA_S*z;mean=la.mean((0,1));sd=la.std((0,1));q=np.quantile(np.exp(la).reshape(-1,16),[.05,.95],axis=0)
results={}
for name,a in [('before',before),('after',after)]:
 center=(a[0]-mean)/sd;width=np.exp(a[0]+1.644853627*a[1])-np.exp(a[0]-1.644853627*a[1])
 results[name]={'alpha_center_rms_reference_sd':float(np.sqrt((center**2).mean())),'median_alpha_width_ratio_reference':float(np.median(width/(q[1]-q[0])))}
results['center_error_reduction']=1-results['after']['alpha_center_rms_reference_sd']/results['before']['alpha_center_rms_reference_sd'];results['production_unchanged']=hashlib.sha256(path.read_bytes()).hexdigest()==digest
(root/'results.json').write_text(json.dumps(results,indent=2));print(results,flush=True)

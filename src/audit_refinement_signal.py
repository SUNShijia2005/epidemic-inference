"""Audit whether the failed 8-step pilot supplies a usable distillation gradient."""
import copy,json
from pathlib import Path
import numpy as np,torch
import brownian_joint_conditional as C
from train_refinement_pilot import sample,logq,SOURCE
root=Path('results_brownian/training_signal_audit_20261013');torch.set_num_threads(1);torch.manual_seed(1144)
y=C.J.simulate(32,1144001)['y'];m=C.Model();m.load_state_dict(torch.load(SOURCE,weights_only=False)['model']);m.eval();teacher=copy.deepcopy(m);opt=torch.optim.Adam(teacher.parameters(),lr=5e-5)
for _ in range(8):
 loss=C.objective(teacher,y,32);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(teacher.parameters(),10);opt.step()
@torch.no_grad()
def paired():
 gain=[]
 for seed in range(1144100,1144116):
  torch.manual_seed(seed);a=C.objective(m,y,128).item();torch.manual_seed(seed);b=C.objective(teacher,y,128).item();gain.append(a-b)
 return {'mean_gain':float(np.mean(gain)),'paired_mc_se':float(np.std(gain,ddof=1)/4)}
result={'eight_step_teacher_elbo_gain':paired(),'distillation_gradient':{}}
for draws in [32,256]:
 gs=[]
 for repeat in range(12):
  torch.manual_seed(1144200+repeat);w=sample(teacher,y,draws);m.zero_grad();(-logq(m,y,w).mean()).backward();gs.append(torch.cat([p.grad.reshape(-1) for p in m.parameters() if p.grad is not None]).detach().clone())
 avg=torch.stack(gs).mean(0);result['distillation_gradient'][str(draws)]={'median_norm':float(np.median([float(g.norm()) for g in gs])),'median_pair_cosine':float(np.median([float(torch.nn.functional.cosine_similarity(gs[i],gs[i+1],dim=0)) for i in range(0,12,2)])),'noise_to_mean_squared_norm':float(torch.stack([(g-avg).square().sum() for g in gs]).mean()/avg.square().sum())}
result['limits']='One fixed new32-case batch; diagnostic, not proof of the general failure cause. No source weights changed.'
(root/'refinement_signal.json').write_text(json.dumps(result,indent=2));print(result)
torch.manual_seed(1144300);m.zero_grad();C.objective(m,y,256).backward();ge=torch.cat([p.grad.reshape(-1) for p in m.parameters() if p.grad is not None]).detach().clone()
torch.manual_seed(1144301);w=sample(teacher,y,256);m.zero_grad();(-logq(m,y,w).mean()).backward();gd=torch.cat([p.grad.reshape(-1) for p in m.parameters() if p.grad is not None]).detach().clone()
result['combined_objective_signal']={'elbo_gradient_norm':float(ge.norm()),'distillation_gradient_norm':float(gd.norm()),'distillation_to_elbo_norm_ratio':float(gd.norm()/ge.norm()),'gradient_cosine':float(torch.nn.functional.cosine_similarity(ge,gd,dim=0)),'combined_clip_multiplier':float(min(1.,10/(ge+gd).norm()))}
(root/'refinement_signal.json').write_text(json.dumps(result,indent=2));print(result['combined_objective_signal'])
torch.manual_seed(1144500)
for step in range(8,256):
 loss=C.objective(teacher,y,32);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(teacher.parameters(),10);opt.step()
result['same_batch_256_step_teacher_elbo_gain']=paired()
(root/'refinement_signal.json').write_text(json.dumps(result,indent=2));print(result['same_batch_256_step_teacher_elbo_gain'])

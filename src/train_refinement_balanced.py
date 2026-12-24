"""Deeper counts-only refinement, cached targets, bounded auxiliary gradients."""
import argparse,copy,hashlib,json,time
from pathlib import Path
import numpy as np,torch
import brownian_joint_conditional as C
from train_refinement_pilot import logq,SOURCE
ROOT=Path('results_brownian/refinement_balanced_20261013')
@torch.no_grad()
def validation(m,y,draws=128):
 with torch.random.fork_rng():
  torch.manual_seed(1220002)
  return sum(C.objective(m,b,draws).item()*len(b) for b in y.split(32))/len(y)
@torch.no_grad()
def target_sample(params,A,draws=64):
 mu,L,k,s=params;cov=torch.cholesky_inverse(L);eps=torch.randn(len(mu),121,draws//2);eps=torch.cat([eps,-eps],-1)
 w=mu[None]+torch.linalg.solve_triangular(L.transpose(-1,-2),eps,upper=True).permute(2,0,1)
 return C.transform(w,mu,cov,k,s,A)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['refined','ordinary'],required=True);a=ap.parse_args();out=ROOT/a.arm;out.mkdir(parents=True,exist_ok=False)
 torch.set_num_threads(1);torch.manual_seed(1210);m=C.Model();m.load_state_dict(torch.load(SOURCE,weights_only=False)['model']);yv=C.J.simulate(512,1220001)['y'];y=C.J.simulate(1024,1210001)['y']
 protocol={'source':str(SOURCE),'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'training_cases':1024,'training_seed':1210001,'validation_seed':1220001,'validation_size':512,'test_seed':1230001,'test_size':1024,'batch':64,'refinement_steps_per_batch':256,'batches':16,'student_steps':512,'ordinary_steps':4608,'likelihood_draws':32,'target_draws':64,'aux_weight':'min(0.05, 0.25 * ELBO gradient norm / auxiliary gradient norm), detached','budget':'both4608 ELBO forward/backward updates of64 cases and32 draws; refined additionally uses target gating, density gradients and caching, not identical wall time','input':'observed counts only; no parameter truth, external posterior or test-time adaptation','prediction':'same original single-forward conditional VAE; architecture unchanged'}
 (out/'protocol.json').write_text(json.dumps(protocol,indent=2));start=time.time();initial=validation(m,yv);best=initial;history=[{'step':0,'validation':initial}]
 def save(step,v):torch.save({'model':m.state_dict(),'architecture':'joint_alpha_conditional','step':step,'validation':v,'protocol':protocol},out/'model.pt')
 save(0,best);cache=[];gates=[]
 if a.arm=='refined':
  for i,b in enumerate(y.split(64)):
   teacher=copy.deepcopy(m);inner=torch.optim.Adam(teacher.parameters(),lr=2e-5)
   for step in range(256):
    loss=C.objective(teacher,b,32);inner.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(teacher.parameters(),10);inner.step()
   # Identical random numbers compare counts ELBO, never parameter truth.
   before=validation(m,b,512);after=validation(teacher,b,512);accepted=after<before
   with torch.no_grad():cache.append(tuple(t.detach().clone() for t in (teacher if accepted else m)(b)))
   gates.append({'batch':i,'elbo_gain':before-after,'accepted':accepted});print('refined batch',i,'gain',before-after,'seconds',time.time()-start,flush=True)
  target=tuple(torch.cat([c[j] for c in cache]) for j in range(4));torch.save({'params':target,'gates':gates,'protocol':protocol},out/'counts_only_targets.pt');(out/'gates.json').write_text(json.dumps(gates,indent=2))
 opt=torch.optim.Adam(m.parameters(),lr=2e-5);steps=512 if a.arm=='refined' else 4608;params=list(m.parameters());gradlog=[]
 scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=1e-6)
 torch.manual_seed(1211001)
 for step in range(steps):
  ix=torch.randperm(len(y))[:64];b=y[ix];opt.zero_grad()
  loss=C.objective(m,b,32)
  if a.arm=='refined':
   ge=torch.autograd.grad(loss,params,allow_unused=True)
   w=target_sample(tuple(t[ix] for t in target),m.A);aux=-logq(m,b,w).mean();ga=torch.autograd.grad(aux,params,allow_unused=True)
   ne=torch.stack([g.square().sum() for g in ge if g is not None]).sum().sqrt();na=torch.stack([g.square().sum() for g in ga if g is not None]).sum().sqrt()
   weight=min(.05,float(.25*ne/(na+1e-12)))
   for p,g,h in zip(params,ge,ga):
    if g is not None or h is not None:p.grad=(g if g is not None else torch.zeros_like(p))+weight*(h if h is not None else 0)
   if step%32==0:gradlog.append({'step':step,'weight':weight,'auxiliary_norm_over_elbo':float(weight*na/(ne+1e-12))})
  else:loss.backward()
  if not torch.isfinite(loss):raise RuntimeError('Nonfinite objective')
  torch.nn.utils.clip_grad_norm_(params,10);opt.step();scheduler.step()
  interval=64 if a.arm=='refined' else 576
  if (step+1)%interval==0:
   v=validation(m,yv);r={'step':step+1,'validation':v,'seconds':time.time()-start};history.append(r);print(r,flush=True)
   if v<best:best=v;save(step+1,v)
   (out/'history.json').write_text(json.dumps(history,indent=2))
 (out/'gradient_balance.json').write_text(json.dumps(gradlog,indent=2));(out/'complete.json').write_text(json.dumps({'best':best,'seconds':time.time()-start,'hash':hashlib.sha256((out/'model.pt').read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':main()

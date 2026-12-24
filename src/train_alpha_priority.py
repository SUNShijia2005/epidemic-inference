"""Counts-only joint wake + alpha marginal wake; unchanged prior/model."""
import argparse,json,hashlib,time,math
from pathlib import Path
import torch
import brownian_joint_attention as A
import brownian_joint_conditional as C
import brownian_joint_iwae as I
ROOT=Path('results_brownian/alpha_priority_20261013')
SOURCE=Path('results_brownian/joint_iwae_20261013/wake/model.pt')
def objective(m,y,draws=128,alpha_weight=4.):
 params=m(y);mu,L,k,s=params
 with torch.no_grad():
  w,_=I.draw(tuple(p.detach() for p in params),m.A,draws)
  ll=C.Likelihood.apply(w.reshape(-1,121).contiguous(),y.repeat(draws,1)).reshape(draws,-1)
  prior=-.5*w.square().sum(-1)-.5*121*math.log(2*math.pi)
 q=I.logq(params,m.A,w);weights=(ll+prior-q.detach()).softmax(0)
 v=torch.cholesky_inverse(L)[:,120,120]
 qa=-.5*((w[:,:,120]-mu[None,:,120]).square()/v[None]+v.log()[None]+math.log(2*math.pi))
 return -(weights*(q+alpha_weight*qa)).sum(0).mean()
@torch.no_grad()
def validate(m,y,draws=128):
 with torch.random.fork_rng():
  torch.manual_seed(1520002);total=0.
  for b in y.split(16):
   lw=I.logweights(m,b,draws);total-=(torch.logsumexp(lw,0)-math.log(draws)).sum().item()
  return total/len(y)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['priority','ordinary'],required=True);a=ap.parse_args();out=ROOT/a.arm;out.mkdir(parents=True,exist_ok=False)
 torch.set_num_threads(1);torch.manual_seed(1510);m=A.Model();m.load_state_dict(torch.load(SOURCE,weights_only=False)['model']);yv=C.J.simulate(512,1520001)['y']
 protocol={'source':str(SOURCE),'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'arm':a.arm,'epochs':60,'training_seeds':[1510000,1510059],'cases_per_epoch':1024,'batch':64,'draws':128,'validation_seed':1520001,'test_seed':1530001,'test_size':2048,'alpha_weight':4. if a.arm=='priority' else 0.,'objective':'joint self-normalized wake plus weighted alpha marginal wake; ordinary is joint wake only','selection':'minimum counts-only 128-sample validation IWAE incl initialization; final 512-sample comparison before test generation','prior':'UNCHANGED logalpha ~ N(log(.2), .2^2); Brownian beta unchanged','labels':False,'external_teacher':False,'calibration':False,'prediction':'same raw single-forward VAE posterior','budget':'same 960 updates and 128 likelihood draws per case; priority adds marginal density gradients','rationale':'joint posterior KL plus 4 times alpha marginal KL shares exact posterior optimum; finite-sample self-normalized wake is biased; no guarantee of better alpha RMSE'}
 (out/'protocol.json').write_text(json.dumps(protocol,indent=2));best=validate(m,yv);history=[{'epoch':0,'validation':best}];start=time.time()
 def save(epoch,v):torch.save({'model':m.state_dict(),'architecture':'joint_alpha_attention','epoch':epoch,'validation':v,'protocol':protocol},out/'model.pt')
 save(0,best);opt=torch.optim.Adam([{'params':[p for n,p in m.named_parameters() if not n.startswith('base.')],'lr':5e-5},{'params':list(m.base.parameters()),'lr':1e-5}]);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,60,eta_min=1e-6)
 for epoch in range(60):
  y=C.J.simulate(1024,1510000+epoch)['y'];torch.manual_seed(1511000+epoch)
  for ix in torch.randperm(1024).split(64):
   opt.zero_grad();loss=objective(m,y[ix],128,protocol['alpha_weight']);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),10,error_if_nonfinite=True);opt.step()
  scheduler.step()
  if (epoch+1)%10==0:
   v=validate(m,yv);row={'epoch':epoch+1,'validation':v,'seconds':time.time()-start};history.append(row);print(row,flush=True)
   if v<best:best=v;save(epoch+1,v)
   (out/'history.json').write_text(json.dumps(history,indent=2))
 (out/'complete.json').write_text(json.dumps({'best':best,'seconds':time.time()-start},indent=2))
if __name__=='__main__':main()

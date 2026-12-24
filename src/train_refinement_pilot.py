"""Counts-derived refinement distillation versus matched ELBO evaluations. Small pilot."""
import argparse,copy,hashlib,json,math,time
from pathlib import Path
import torch
import brownian_joint_conditional as C
ROOT=Path('results_brownian/refinement_pilot_20261013')
SOURCE=Path('results_brownian/joint_conditional_20261013/conditional/model.pt')

def logq(model,y,w):
 mu,L,k,s=model(y);cov=torch.cholesky_inverse(L);v=cov[:,120,120];da=w[:,:,120]-mu[None,:,120];z=da/v.sqrt()[None]
 slope=cov[:,:120,120]/v[:,None]
 loc=mu[None,:,:120]+da[:,:,None]*slope[None]+(da.square()-v[None])[:,:,None]*k[None]
 path=(w[:,:,:120]-loc)@model.A[:,:120].T
 path=path*torch.exp(-z.tanh()[:,:,None]*s[None])
 residual=torch.cat([path[...,:1]/model.A[0,0],path.diff(dim=-1)/model.A[1,1]],-1)
 base=torch.cat([da[:,:,None]*slope[None]+residual,da[:,:,None]],-1)
 standardized=torch.einsum('bij,sbi->sbj',L,base)
 return L.diagonal(dim1=-2,dim2=-1).log().sum(-1)[None]-.5*standardized.square().sum(-1)-.5*121*math.log(2*math.pi)-z.tanh()*s.sum(-1)[None]

@torch.no_grad()
def sample(model,y,n=32):
 mu,L,k,s=model(y);cov=torch.cholesky_inverse(L);e=torch.randn(len(y),121,n,dtype=y.dtype)
 w=mu[None]+torch.linalg.solve_triangular(L.transpose(-1,-2),e,upper=True).permute(2,0,1)
 return C.transform(w,mu,cov,k,s,model.A)

@torch.no_grad()
def validation(m,y,draws=128):
 with torch.random.fork_rng():
  torch.manual_seed(920002)
  return sum(C.objective(m,b,draws).item()*len(b) for b in y.split(16))/len(y)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['refined','ordinary'],required=True);a=ap.parse_args();out=ROOT/a.arm;out.mkdir(parents=True,exist_ok=False)
 torch.set_num_threads(1);torch.manual_seed(910)
 m=C.Model();m.load_state_dict(torch.load(SOURCE,weights_only=False)['model'])
 protocol={'arm':a.arm,'rounds':120,'batch':32,'inner_steps':8,'draws':32,'training_seeds':[910000,910119],'validation_seed':920001,'validation_size':256,'test_seed':930001,'test_size':1024,'budget':'9 ELBO forward/backward evaluations per round for both arms; refined adds one density distillation calculation and copying overhead, wall times recorded','objective':'refined: adapted counts-only teacher then student ELBO + forward-KL cross entropy; ordinary: 9 ELBO steps','inputs':'observed counts only, no parameter truths or external posterior samples','prediction':'unchanged one forward pass; no test adaptation','source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest()}
 (out/'protocol.json').write_text(json.dumps(protocol,indent=2));yv=C.J.simulate(256,920001)['y'];best=validation(m,yv);history=[]
 def save(i,v):torch.save({'model':m.state_dict(),'architecture':'joint_alpha_conditional','round':i,'validation':v,'protocol':protocol},out/'model.pt')
 save(0,best);opt=torch.optim.Adam(m.parameters(),lr=2e-5);start=time.time()
 for i in range(120):
  y=C.J.simulate(32,910000+i)['y']
  if a.arm=='refined':
   teacher=copy.deepcopy(m);inner=torch.optim.Adam(teacher.parameters(),lr=5e-5)
   for _ in range(8):
    loss=C.objective(teacher,y,32);inner.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(teacher.parameters(),10);inner.step()
   w=sample(teacher,y);loss=C.objective(m,y,32)-logq(m,y,w).mean()
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),10);opt.step()
  else:
   for _ in range(9):
    loss=C.objective(m,y,32);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),10);opt.step()
  if not torch.isfinite(loss):raise RuntimeError('Nonfinite training objective')
  if (i+1)%20==0:
   val=validation(m,yv);r={'round':i+1,'validation':val,'seconds':time.time()-start};history.append(r);print(r,flush=True)
   if val<best:best=val;save(i+1,val)
   (out/'history.json').write_text(json.dumps(history,indent=2))
 (out/'complete.json').write_text(json.dumps({'seconds':time.time()-start,'best':best,'hash':hashlib.sha256((out/'model.pt').read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':main()

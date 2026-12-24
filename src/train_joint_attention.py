"""Matched fresh-data attention/continuation experiment, counts-only selection."""
import argparse,json,hashlib,time
from pathlib import Path
import torch
import brownian_joint_conditional as C
import brownian_joint_attention as A
ROOT=Path('results_brownian/joint_attention_20261013')
SOURCE=Path('results_brownian/refinement_balanced_20261013/ordinary/model.pt')
@torch.no_grad()
def validation(m,y,draws=128):
 with torch.random.fork_rng():
  torch.manual_seed(1320002)
  return sum(C.objective(m,b,draws).item()*len(b) for b in y.split(32))/len(y)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['attention','ordinary'],required=True);a=ap.parse_args()
 out=ROOT/a.arm;out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);torch.manual_seed(1310)
 m=A.Model() if a.arm=='attention' else C.Model()
 missing,unexpected=m.load_state_dict(torch.load(SOURCE,weights_only=False)['model'],strict=False)
 assert not unexpected and all(k.startswith('context_') for k in missing)
 protocol={'source':str(SOURCE),'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'arm':a.arm,'epochs':60,'training_seeds':[1310000,1310059],'cases_per_epoch':1024,'validation_seed':1320001,'validation_size':512,'test_seed':1330001,'test_size':1024,'draws':32,'batch':64,'selection':'minimum counts validation objective including initialization; final 512-draw comparison before test generation','budget':'960 ELBO updates per arm; attention has extra compute per update','inputs':'120 observed counts only, full-series smoothing','truth_labels':False,'teacher':False,'calibration':False,'prediction_time_optimization':False,'change':'content-dependent attention over existing temporal features; posterior family, SIR decoder and priors unchanged'}
 (out/'protocol.json').write_text(json.dumps(protocol,indent=2));yv=C.J.simulate(512,1320001)['y'];best=validation(m,yv);history=[{'epoch':0,'validation':best}];start=time.time()
 def save(epoch,v):torch.save({'model':m.state_dict(),'architecture':'joint_alpha_attention' if a.arm=='attention' else 'joint_alpha_conditional','epoch':epoch,'validation':v,'protocol':protocol},out/'model.pt')
 save(0,best)
 groups=[{'params':[p for n,p in m.named_parameters() if not n.startswith('context_')],'lr':2e-5}]
 if a.arm=='attention':groups.append({'params':[p for n,p in m.named_parameters() if n.startswith('context_')],'lr':1e-4})
 opt=torch.optim.Adam(groups);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,60,eta_min=1e-6)
 for epoch in range(60):
  y=C.J.simulate(1024,1310000+epoch)['y'];torch.manual_seed(1311000+epoch)
  for ix in torch.randperm(1024).split(64):
   opt.zero_grad();loss=C.objective(m,y[ix],32)
   if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
   loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),10);opt.step()
  scheduler.step()
  if (epoch+1)%5==0:
   v=validation(m,yv);row={'epoch':epoch+1,'validation':v,'seconds':time.time()-start};history.append(row);print(row,flush=True)
   if v<best:best=v;save(epoch+1,v)
   (out/'history.json').write_text(json.dumps(history,indent=2))
 (out/'complete.json').write_text(json.dumps({'best':best,'seconds':time.time()-start},indent=2))
if __name__=='__main__':main()

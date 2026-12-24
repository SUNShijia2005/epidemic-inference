"""Matched likelihood budget: IWAE-DReG versus ordinary ELBO, same VAE."""
import argparse,json,hashlib,time
from pathlib import Path
import torch
import brownian_joint_attention as A
import brownian_joint_conditional as C
import brownian_joint_iwae as I
ROOT=Path('results_brownian/joint_iwae_20261013')
SOURCE=Path('results_brownian/joint_attention_20261013/attention/model.pt')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['iwae','ordinary','wake'],required=True);a=ap.parse_args();out=ROOT/a.arm;out.mkdir(parents=True,exist_ok=False)
 torch.set_num_threads(1);torch.manual_seed(1410);m=A.Model();m.load_state_dict(torch.load(SOURCE,weights_only=False)['model'])
 protocol={'source':str(SOURCE),'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'arm':a.arm,'epochs':80,'train_seeds':[1410000,1410079],'cases_per_epoch':1024,'validation_seed':1420001,'validation_size':512,'test_seed':1430001,'test_size':2048,'batch':64,'draws':64,'budget':'1280 updates with 64 likelihood draws per case for both arms; IWAE adds exact posterior density computations','learning_rate_heads':1e-4,'learning_rate_base':2e-5,'objective':'64-sample IWAE with DReG' if a.arm=='iwae' else 'ordinary ELBO with analytic KL and 64 antithetic likelihood draws','selection':'common 128-sample validation IWAE including initialization; final 512-sample comparison before generating test','inputs':'observed cases only','parameter_labels':False,'teacher':False,'calibration':False,'prediction':'unchanged original VAE posterior, single encoder pass, no weighting or local optimization','prior_and_decoder':'unchanged; fixed generative parameters'}
 if a.arm=='wake':protocol['objective']='64-sample reweighted wake encoder update; finite-sample self-normalized approximation to inclusive posterior KL, no external teacher'
 (out/'protocol.json').write_text(json.dumps(protocol,indent=2));yv=C.J.simulate(512,1420001)['y'];best,_=I.validation(m,yv,128);history=[{'epoch':0,'validation':best}];start=time.time()
 def save(epoch,v):torch.save({'model':m.state_dict(),'architecture':'joint_alpha_attention','epoch':epoch,'validation':v,'protocol':protocol},out/'model.pt')
 save(0,best)
 groups=[{'params':[p for n,p in m.named_parameters() if not n.startswith('base.')],'lr':1e-4},{'params':list(m.base.parameters()),'lr':2e-5}]
 opt=torch.optim.Adam(groups);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,80,eta_min=2e-6)
 for epoch in range(80):
  y=C.J.simulate(1024,1410000+epoch)['y'];torch.manual_seed(1411000+epoch)
  for ix in torch.randperm(1024).split(64):
   opt.zero_grad();loss={'iwae':I.objective,'ordinary':C.objective,'wake':I.wake_objective}[a.arm](m,y[ix],64)
   if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
   loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),10,error_if_nonfinite=True);opt.step()
  scheduler.step()
  if (epoch+1)%10==0:
   v,ess=I.validation(m,yv,128);row={'epoch':epoch+1,'validation':v,'median_ess':ess.median().item(),'seconds':time.time()-start};history.append(row);print(row,flush=True)
   if v<best:best=v;save(epoch+1,v)
   (out/'history.json').write_text(json.dumps(history,indent=2))
 (out/'complete.json').write_text(json.dumps({'best':best,'seconds':time.time()-start},indent=2))
if __name__=='__main__':main()

"""Counts-only joint importance correction of frozen VAE; diagnostic, not filtering."""
import json,hashlib,time
from pathlib import Path
import numpy as np
import torch
import brownian_joint_conditional as C
from train_refinement_pilot import logq,sample
from joint_brownian_reference import JointPosterior
ROOT=Path('results_brownian/joint_importance_20261013');SOURCE=Path('results_brownian/joint_conditional_20261013/conditional/model.pt')

def weighted_quantile(x,w,q):
 ix=np.argsort(x,axis=0);xx=np.take_along_axis(x,ix,axis=0);ww=np.take_along_axis(w,ix,axis=0);cdf=ww.cumsum(0)
 return np.take_along_axis(xx,(cdf<q).sum(0)[None].clip(max=len(x)-1),axis=0)[0]

class ExpandedAlpha(torch.nn.Module):
 def __init__(self,base):
  super().__init__();self.base=base;self.A=base.A
 def forward(self,y):
  mu,L,k,s=self.base(y);L=L.clone();L[:,120,120]/=1.5
  return mu,L,k,s

@torch.no_grad()
def infer(m,y,draws,seed,defensive=False):
 if draws<2 or draws%2:raise ValueError('Draws must be a positive even number >=2')
 torch.manual_seed(seed);y=torch.as_tensor(y,dtype=torch.float64);
 if y.ndim!=2 or y.shape[1]!=120 or not len(y) or not torch.isfinite(y).all() or (y<0).any():raise ValueError('Expected finite nonnegative counts (N,120)')
 if defensive:
  expanded=ExpandedAlpha(m);w=torch.cat([sample(m,y,draws//2),sample(expanded,y,draws-draws//2)])
  lq=(torch.logaddexp(logq(m,y,w),logq(expanded,y,w))-np.log(2)).numpy()
 else:
  w=sample(m,y,draws);lq=logq(m,y,w).numpy()
 lp,_=JointPosterior(np.tile(y.numpy(),(draws,1)))(w.reshape(-1,121).numpy());lw=lp.reshape(draws,len(y))-lq
 weights=np.exp(lw-lw.max(0));weights/=weights.sum(0)
 z=w.numpy();alpha=np.exp(C.ALPHA_M+C.ALPHA_S*z[:,:,120]);beta=np.exp(np.log(.35)+.25*z[:,:,:1]+np.concatenate([np.zeros_like(z[:,:,:1]),.05*z[:,:,1:120].cumsum(-1)],-1))
 out={}
 for par,x in [('alpha',alpha),('beta',beta)]:
  ww=weights if x.ndim==2 else np.broadcast_to(weights[:,:,None],x.shape)
  out[par+'_mean']=(x*ww).sum(0);out[par+'_lo90']=weighted_quantile(x,ww,.05);out[par+'_hi90']=weighted_quantile(x,ww,.95)
 return out,{'ess':1/(weights**2).sum(0),'max_weight':weights.max(0)}

@torch.no_grad()
def predict_weighted(model,y,draws=4096,seed=1044000):
 y=torch.as_tensor(y,dtype=torch.float64)
 if y.ndim==1:y=y[None]
 if y.ndim!=2 or y.shape[1]!=120 or not len(y) or not torch.isfinite(y).all() or (y<0).any():raise ValueError('Expected finite nonnegative counts (N,120)')
 model=model.double().eval();parts=[]
 with torch.random.fork_rng():
  for i,batch in enumerate(y.split(16)):
   p,d=infer(model,batch,draws,seed+i,True)
   p.update({'importance_ess':d['ess'],'importance_max_weight':d['max_weight'],'importance_unstable':(d['ess']<100)|(d['max_weight']>.1)})
   parts.append(p)
 return {k:torch.from_numpy(np.concatenate([p[k] for p in parts])) for k in parts[0]}

def main():
 ROOT.mkdir(exist_ok=False);torch.set_num_threads(1)
 m=C.Model().double();m.load_state_dict(torch.load(SOURCE,weights_only=False)['model']);m.eval()
 ref=Path('results_brownian/joint_reference_20261012_fine');y=np.load(ref/'observations.npy')[:16]
 protocol={'cases':'fixed first16 existing diagnostic cases','draws_per_case_per_repeat':4096,'repeats':4,'method':'joint proposal from frozen VAE, weights proportional to counts likelihood times prior divided by VAE density','truth_or_reference_for_weights':False,'training':False,'prediction_change':'extra joint sampling and SIR likelihood evaluation; retrospective smoothing, not particle filtering or one-pass VAE','source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest()}
 (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2));summaries=[];quality=[];start=time.time()
 for repeat in range(4):
  p,d=infer(m,y,4096,1040100+repeat);summaries.append(p);quality.append(d);np.savez_compressed(ROOT/f'repeat{repeat}.npz',**p,**d);print('repeat',repeat,'seconds',time.time()-start,'minESS',d['ess'].min(),flush=True)
 # Numerical reference used only after frozen weights and outputs are saved.
 assert json.loads((ref/'convergence.json').read_text())['all_passed']
 z=np.load(ref/'samples.npz')['w'][:,:,:16,120].astype(float);aa=np.exp(C.ALPHA_M+C.ALPHA_S*z);refmean=aa.mean((0,1));refsd=aa.std((0,1));q=np.quantile(aa.reshape(-1,16),[.05,.95],axis=0)
 baseline=C.Model();baseline.load_state_dict(torch.load(SOURCE,weights_only=False)['model']);baseline.eval();old=C.predict(baseline,y)
 means=np.stack([p['alpha_mean'] for p in summaries]);widths=np.stack([p['alpha_hi90']-p['alpha_lo90'] for p in summaries]);ess=np.stack([d['ess'] for d in quality]);mw=np.stack([d['max_weight'] for d in quality])
 result={'before_center_rms_reference_sd':float(np.sqrt(np.mean(((old['alpha_mean'].numpy()-refmean)/refsd)**2))),'corrected_center_rms_reference_sd_each_repeat':np.sqrt(np.mean(((means-refmean)/refsd)**2,axis=1)).tolist(),'before_median_width_ratio':float(np.median((old['alpha_hi90'].numpy()-old['alpha_lo90'].numpy())/(q[1]-q[0]))),'corrected_median_width_ratio_each_repeat':np.median(widths/(q[1]-q[0]),axis=1).tolist(),'ess_min':float(ess.min()),'ess_median':float(np.median(ess)),'max_single_weight':float(mw.max()),'max_repeat_mean_sd_over_reference_sd':float((means.std(0,ddof=1)/refsd).max()),'seconds':time.time()-start,'scope':'16 reused diagnostic cases, not new generalization test; importance estimates finite-sample and may have unstable tails'}
 (ROOT/'diagnostic.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
if __name__=='__main__':main()

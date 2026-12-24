"""Oracle conditional diagnostics only: never train, calibrate or deploy a VAE."""
import json,hashlib
from pathlib import Path
import numpy as np
import torch
import joint_brownian_reference as R
from brownian_mcmc import diagnostics
ROOT=Path('results_brownian/fixed_parameter_diagnostic_20261013')
REF=Path('results_brownian/joint_reference_20261012_fine')

def summarize(values):
 return {'mean':values.mean(0),'lo':np.quantile(values,.05,axis=0),'hi':np.quantile(values,.95,axis=0)}
def metrics(p,t):
 return {'rmse':float(np.sqrt(((p['mean']-t)**2).mean())),'coverage90':float(((t>=p['lo'])&(t<=p['hi'])).mean()),'mean_width90':float((p['hi']-p['lo']).mean())}

def main():
 ROOT.mkdir(exist_ok=False);torch.set_num_threads(1)
 path=Path('results_brownian/joint_conditional_20261013/conditional/model.pt');digest=hashlib.sha256(path.read_bytes()).hexdigest()
 y=np.load(REF/'observations.npy')[:16];truth=np.load(REF/'truth_for_later_evaluation.npz')
 truew=torch.randn(32,121,generator=torch.Generator().manual_seed(520001)).double().numpy()[:16]
 assert np.allclose(np.exp(np.log(.2)+.2*truew[:,120]),truth['alpha'][:16])
 protocol={'cases':'first16 of previous diagnostic seed520001, fixed before results','known_beta':'oracle true full beta trajectory; alpha inferred on 1D prior grid','known_alpha':'oracle true alpha;120 beta coordinates inferred by HMC','purpose':'isolate parameter tradeoff under same SIR likelihood; numerical conditional inference, NOT a retrained VAE comparison','truth_authorization':'known parameter supplied only in these explicitly requested oracle controls','training_or_calibration':False,'unknown_parameter_truth_used_for_inference':False,'production_checkpoint_sha256':digest}
 (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2))
 # One-dimensional conditional posterior with known beta. Alpha truth is not input.
 def grid(n):
  z=np.linspace(-8,8,n);aa=np.exp(np.log(.2)+.2*z);out={'mean':[],'lo':[],'hi':[]};edges=[]
  for i in range(16):
   w=np.zeros((n,121));w[:,:120]=truew[i,:120];w[:,120]=z
   lp,_=R.JointPosterior(np.repeat(y[i:i+1],n,axis=0))(w);p=np.exp(lp-lp.max());p/=p.sum();cdf=p.cumsum()
   out['mean'].append(p@aa);out['lo'].append(np.interp(.05,cdf,aa));out['hi'].append(np.interp(.95,cdf,aa));edges.append(p[:5].sum()+p[-5:].sum())
  return {k:np.array(v) for k,v in out.items()},max(edges)
 coarse,_=grid(1601);fine,edge=grid(3201);err=max(float(np.max(np.abs(fine[k]-coarse[k]))) for k in fine)
 assert edge<1e-8 and err<.0003,(edge,err)
 np.savez_compressed(ROOT/'known_beta_alpha.npz',**fine)
 (ROOT/'grid_check.json').write_text(json.dumps({'max_endpoint_or_mean_difference':err,'boundary_mass':edge},indent=2));print('alpha grid done',flush=True)
 # Independent standard-normal dummy coordinate keeps the existing sampler shape.
 # It is not alpha: the likelihood always receives the fixed true alpha instead.
 class FixedAlpha(R.JointPosterior):
  def __call__(self,w):
   v=w.copy();fixed=np.tile(truew[:,120],len(w)//16);v[:,120]=fixed
   lp,g=super().__call__(v);lp+=.5*fixed**2-.5*w[:,120]**2;g[:,120]=-w[:,120]
   return lp,g
 pre=np.load(REF/'preconditioner.npz');mu=pre['mu'][:16].copy();A=pre['A'][:16];cov=A@A.transpose(0,2,1);cross=cov[:,:120,120];var=cov[:,120,120]
 mu[:,:120]+=cross/var[:,None]*(truew[:,120]-mu[:,120])[:,None];mu[:,120]=0
 cc=cov[:,:120,:120]-cross[:,:,None]*cross[:,None,:]/var[:,None,None]
 preA=np.zeros((16,121,121));preA[:,:120,:120]=np.linalg.cholesky(cc);preA[:,120,120]=1
 # Finite-difference check of the actual fixed-alpha target, including dummy.
 post=FixedAlpha(y);lp,g=post(mu)
 for j in [0,60,120]:
  d=np.zeros_like(mu);d[:,j]=1e-5;numeric=(post(mu+d)[0]-post(mu-d)[0])/2e-5
  assert np.max(np.abs(numeric-g[:,j])/(1+np.abs(g[:,j])))<1e-4
 arr,logps,div=R.sample(y,mu,preA,ROOT,warmup=1000,draws=2000,seed=1010101,step_scale=.25,posterior_factory=FixedAlpha)
 rows=[]
 for i in range(16):
  z=arr[:,:,i].astype(float);lb=np.log(.35)+.25*z[:,:,:1]+np.concatenate([np.zeros_like(z[:,:,:1]),.05*z[:,:,1:120].cumsum(-1)],-1)
  r,b,t=diagnostics(np.concatenate([z,lb,logps[:,:,i,None]],-1));dv=int(div.reshape(4,16)[:,i].sum());passed=bool(r.max()<1.01 and b.min()>=400 and t.min()>=400 and dv==0)
  rows.append({'case':i,'max_rhat':float(r.max()),'min_bulk_ess':float(b.min()),'min_tail_ess':float(t.min()),'divergences':dv,'passed':passed})
 conv={'cases':rows,'all_passed':all(x['passed'] for x in rows),'dummy_coordinate':'independent standard normal, not alpha'};(ROOT/'convergence.json').write_text(json.dumps(conv,indent=2))
 if not conv['all_passed']:raise RuntimeError('Conditional reference failed; no comparison published')
 joint=np.load(REF/'samples.npz')['w'][:,:,:16].astype(float);assert json.loads((REF/'convergence.json').read_text())['all_passed']
 def beta(z):return np.exp(np.log(.35)+.25*z[...,:1]+np.concatenate([np.zeros_like(z[...,:1]),.05*z[...,1:120].cumsum(-1)],-1))
 jointbeta=summarize(beta(joint).reshape(-1,16,120));fixedbeta=summarize(beta(arr.astype(float)).reshape(-1,16,120));jointalpha=summarize(np.exp(np.log(.2)+.2*joint[:,:,:,120]).reshape(-1,16))
 results={'joint_numerical':{'alpha':metrics(jointalpha,truth['alpha'][:16]),'beta':metrics(jointbeta,truth['beta'][:16])},'known_beta':{'alpha':metrics(fine,truth['alpha'][:16])},'known_alpha':{'beta':metrics(fixedbeta,truth['beta'][:16])},'median_conditional_to_joint_width_ratio':{'alpha':float(np.median((fine['hi']-fine['lo'])/(jointalpha['hi']-jointalpha['lo']))),'beta':float(np.median((fixedbeta['hi']-fixedbeta['lo'])/(jointbeta['hi']-jointbeta['lo'])))},'limitations':'16 oracle diagnostic epidemics, no population coverage claim; numerical conditional results do not demonstrate VAE correctness or prove non-identifiability'}
 assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
 (ROOT/'results.json').write_text(json.dumps(results,indent=2));print(results,flush=True)
if __name__=='__main__':main()

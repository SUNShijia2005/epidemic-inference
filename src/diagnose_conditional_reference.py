"""Frozen models vs existing same-model reference, evaluation only, no fitting."""
import json,hashlib
from pathlib import Path
import numpy as np
import torch
import brownian_joint_curved as J
import brownian_joint_conditional as C
@torch.no_grad()
def main():
 torch.set_num_threads(1);out=Path('results_brownian/joint_conditional_20261013');ref=Path('results_brownian/joint_reference_20261012_fine')
 assert json.loads((ref/'convergence.json').read_text())['all_passed']
 selection=json.loads((out/'final_selection.json').read_text())
 w=np.load(ref/'samples.npz')['w'][:,:,:,120].astype(float);la=J.ALPHA_M+J.ALPHA_S*w;lm=la.mean((0,1));sd=la.std((0,1));aa=np.exp(la);lo,hi=np.quantile(aa.reshape(-1,32),[.05,.95],axis=0)
 y=torch.from_numpy(np.load(ref/'observations.npy'));result={}
 for name,path in [('original',Path('results_brownian/joint_end_to_end_20261012/joint/model.pt')),('conditional',out/'conditional/model.pt')]:
  assert hashlib.sha256(path.read_bytes()).hexdigest()==selection['hashes'][name]
  backend=C if name=='conditional' else J;m=backend.Model();m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval()
  params=m(y);mu,L=params[:2];p=backend.predict(m,y)
  center=(J.ALPHA_M+J.ALPHA_S*mu[:,120].numpy()-lm)/sd
  width=(p['alpha_hi90'].numpy()-p['alpha_lo90'].numpy())/(hi-lo)
  r={'alpha_center_rms_reference_sd':float(np.sqrt((center**2).mean())),'median_alpha_interval_width_vs_reference':float(np.median(width))}
  if name=='conditional':r['mean_abs_conditional_scale_coefficient']=float(params[3].abs().mean());r['max_abs_conditional_scale_coefficient']=float(params[3].abs().max())
  result[name]=r
 result['scope']='Same 32 earlier diagnostic cases, not independent population accuracy. No truths or reference samples used for training or selection; frozen comparison only.'
 (out/'reference_diagnostic.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main()

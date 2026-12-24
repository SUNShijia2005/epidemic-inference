import sys
sys.path.insert(0,'src')
import json,hashlib
from pathlib import Path
import numpy as np
import torch
import brownian_joint_curved as J
from audit_joint_inference_20261012 import Local,score,alpha_summary
root=Path('results_brownian/joint_reference_20261012_fine')
torch.set_num_threads(1);torch.manual_seed(520301)
y=torch.from_numpy(np.load(root/'observations.npy'))
m=J.Model();m.load_state_dict(torch.load('results_brownian/joint_alpha_curved/model.pt',weights_only=False)['model']);m.eval()
with torch.no_grad():mu,L,k=m(y)
y=y.double();mu=mu.double();L=L.double();k=k.double()
local=Local(mu,L,k,False);base,_,reps=score(local,y)
opt=torch.optim.Adam([local.delta],lr=.01);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,750,eta_min=.0001)
for step in range(750):
 e=torch.randn(16,len(y),121,dtype=y.dtype);e=torch.cat([e,-e])
 loss=local.objective(y,e).sum();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(local.parameters(),20);opt.step();sched.step()
 if (step+1)%250==0:print(step+1,flush=True)
end,_,er=score(local,y)
with torch.no_grad():mm,CC=local.distribution()
# Save fitted result BEFORE opening numerical reference. No truth file is read.
np.savez_compressed(root/'counts_only_local_center.npz',mu=mm.numpy(),C=CC.numpy())
torch.save(local.state_dict(),root/'counts_only_local_center.pt')
gain=base-end;se=(reps-er).std(0)/8**.5
w=np.load(root/'samples.npz')['w'][:,:,:,120].astype(float)
ref=w.mean((0,1));sd=w.std((0,1));old=(mu[:,120].numpy()-ref)/sd;new=(mm[:,120].numpy()-ref)/sd
r={'purpose':'Counts-only diagnostic, not deployed VAE, no teacher or truth inputs','steps':750,'fixed':'Gaussian covariance and quadratic shear','mean_elbo_gain':float(gain.mean()),'cases_gain_over_2mcse':int((gain>2*se).sum()),'initial_alpha_center_rms_reference_sd':float(np.sqrt((old**2).mean())),'local_alpha_center_rms_reference_sd':float(np.sqrt((new**2).mean())),'per_case_initial_center':old.tolist(),'per_case_local_center':new.tolist()}
(root/'counts_only_local_center.json').write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)

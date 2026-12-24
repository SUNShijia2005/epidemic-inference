import json
from pathlib import Path
import numpy as np,torch
import brownian_joint_conditional as C
from diagnose_joint_importance import infer,SOURCE,ROOT
torch.set_num_threads(1);m=C.Model().double();m.load_state_dict(torch.load(SOURCE,weights_only=False)['model']);m.eval()
ref=Path('results_brownian/joint_reference_20261012_fine');y=np.load(ref/'observations.npy')[:16];pp=[];dd=[]
for i in range(4):
 p,d=infer(m,y,4096,1040200+i,True);pp.append(p);dd.append(d);np.savez_compressed(ROOT/f'defensive{i}.npz',**p,**d)
z=np.load(ref/'samples.npz')['w'][:,:,:16,120].astype(float);aa=np.exp(C.ALPHA_M+C.ALPHA_S*z);mean=aa.mean((0,1));sd=aa.std((0,1));means=np.stack([p['alpha_mean'] for p in pp]);ess=np.stack([d['ess'] for d in dd]);mw=np.stack([d['max_weight'] for d in dd]);r={'method':'50:50 original proposal and 1.5x alpha base SD; exact mixture density in weights; target unchanged','ess_min':float(ess.min()),'ess_median':float(np.median(ess)),'max_weight':float(mw.max()),'center_rms_reference_sd_each_repeat':np.sqrt(np.mean(((means-mean)/sd)**2,1)).tolist(),'max_repeat_mean_sd_reference_sd':float((means.std(0,ddof=1)/sd).max())};(ROOT/'defensive_diagnostic.json').write_text(json.dumps(r,indent=2));print(r)

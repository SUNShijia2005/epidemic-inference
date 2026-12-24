"""Full-series smoothing from 120 daily counts, no temperature required."""
import argparse
import hashlib,json
from pathlib import Path
import numpy as np
import torch
import brownian_beta_vae as B

def main():
    ap=argparse.ArgumentParser();ap.add_argument('counts')
    ap.add_argument('--checkpoint',default='results_brownian/joint_iwae_20261013/wake/model.pt')
    ap.add_argument('--output',required=True)
    ap.add_argument('--importance-draws',type=int,default=0,help='Experimental joint importance correction; even draw count (e.g.4096), adds SIR computations and reliability flags')
    ap.add_argument('--calibration',help='Optional saved split-conformal calibration; adds separately labeled intervals')
    a=ap.parse_args();torch.set_num_threads(1)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    if ck.get('architecture')=='joint_alpha_attention':
        import brownian_joint_attention as backend
    elif ck.get('architecture')=='joint_alpha_fullprecision':
        import brownian_joint_fullprecision as backend
    elif ck.get('architecture')=='joint_alpha_conditional':
        import brownian_joint_conditional as backend
    elif ck.get('architecture')=='joint_alpha_curved':
        import brownian_joint_curved as backend
    elif ck.get('architecture')=='joint_alpha_flexible':
        import brownian_joint_flexible as backend
    elif ck.get('architecture')=='joint_alpha_coupled':
        import brownian_joint_coupled as backend
    elif ck.get('architecture')=='joint_alpha_temporal':
        import brownian_joint_vae as backend
    elif ck.get('architecture')=='temporal':
        import brownian_temporal_vae as backend
    elif ck.get('architecture')=='continued_mlp' or 'I+UU.T' in ck.get('protocol',{}).get('posterior',''):
        import brownian_precision_vae as backend
    elif 'posterior' in ck.get('protocol',{}):
        import brownian_markov_vae as backend
    else:
        backend=B
    model=backend.Model();model.load_state_dict(ck['model']);model.eval()
    out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    if a.importance_draws:
        if ck.get('architecture')!='joint_alpha_conditional':raise ValueError('Importance correction currently supports joint_alpha_conditional checkpoints only')
        from diagnose_joint_importance import predict_weighted
        result=predict_weighted(model,np.load(a.counts,allow_pickle=False),a.importance_draws)
    else:
        result=backend.predict(model,np.load(a.counts,allow_pickle=False))
    if a.calibration:
        if ck.get('architecture','').startswith('joint_alpha'):
            raise ValueError('Joint-alpha models use raw learned posterior intervals; truth-based calibration is disabled')
        from calibrate_brownian_intervals import apply
        calibration=json.loads(Path(a.calibration).read_text())
        digest=hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest()
        if digest!=calibration['checkpoint_sha256']:
            raise ValueError('Calibration belongs to a different model checkpoint')
        q=torch.tensor(calibration['q'],dtype=torch.float32)
        if q.shape!=(120,) or not torch.isfinite(q).all() or (q<0).any() or calibration['nominal']!=.9:
            raise ValueError('Invalid calibration')
        calibrated=apply(result,q)
        result['beta_calibrated_lo90']=calibrated['beta_lo90']
        result['beta_calibrated_hi90']=calibrated['beta_hi90']
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,**{k:v.numpy() for k,v in result.items()})
    print(out)

if __name__=='__main__':main()

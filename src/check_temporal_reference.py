"""Optional post-training diagnostic on the previous 20-case reference set.
No training or selection is performed here; no beta truth is read.
"""
import json
from pathlib import Path
import numpy as np
import torch
import brownian_beta_vae as B
import brownian_precision_vae as P
import brownian_temporal_vae as T
OUT=Path('results_brownian/temporal')

def main():
    torch.set_num_threads(1);ref=Path('results_brownian/mcmc/reference')
    logs=np.load(ref/'samples.npz')['w'].astype(float)
    logs=B.LOG_INITIAL+.25*logs[...,:1]+np.concatenate([np.zeros_like(logs[...,:1]),.05*logs[...,1:].cumsum(-1)],-1)
    logs=logs.reshape(-1,20,120);mm=logs.mean(0);ms=logs.std(0,ddof=1)
    y=np.load(ref/'observations.npy');result={}
    for arm in ['original','continued_mlp','temporal']:
        path=Path('results_brownian/precision/model.pt') if arm=='original' else OUT/arm/'model.pt'
        ck=torch.load(path,weights_only=False);m=T.Model() if arm=='temporal' else P.Model();m.load_state_dict(ck['model']);m.eval()
        p=P.predict(m,y);lm=(p['beta_lo90'].log()+p['beta_hi90'].log()).numpy()/2
        sd=(p['beta_hi90'].log()-p['beta_lo90'].log()).numpy()/(2*1.644853627)
        mass=(np.abs(logs-lm)<=1.644853627*sd).mean(0)
        result[arm]={'reference_mass':float(mass.mean()),'standardized_center_rms':float(np.sqrt(np.mean(((lm-mm)/ms)**2))),
            'median_log_sd_ratio':float(np.median(sd/ms))}
    (OUT/'reference_check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
    with (OUT/'REPORT.md').open('a') as f:f.write('\n## Previously used reference cases (diagnostic only)\n\nSingle-forward outputs compared against the old20-case MCMC set; this set is not a fresh generalization test and was not used for selection or supervision. No truth was read.\n\n```json\n'+json.dumps(result,indent=2)+'\n```\n')

if __name__=='__main__':main()

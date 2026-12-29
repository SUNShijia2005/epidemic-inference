"""Frozen model confirmation, no selection or interval tuning."""
import json
from pathlib import Path
import numpy as np
import torch
import brownian_beta_vae as B
import brownian_precision_vae as P
OUT=Path('results_brownian/precision')

def metrics(p,truth):
    lm=(p['beta_hi90'].log()+p['beta_lo90'].log())/2
    sd=(p['beta_hi90'].log()-p['beta_lo90'].log())/(2*1.644853627)
    z=(truth.log()-lm)/sd
    result={'rmse':(p['beta_mean']-truth).square().mean().sqrt().item(),
        'coverage90':(z.abs()<=1.644853627).float().mean().item(),
        'width90':(p['beta_hi90']-p['beta_lo90']).mean().item(),
        'coverage_by_30days':[(z[:,i:i+30].abs()<=1.644853627).float().mean().item() for i in range(0,120,30)],
        'standardized_error_bias':z.mean().item(),'standardized_error_rms':z.square().mean().sqrt().item(),
        'nominal_vs_empirical':{str(level):(z.abs()<=torch.distributions.Normal(0,1).icdf(torch.tensor((1+level)/2))).float().mean().item() for level in [.5,.8,.9,.95]}}
    return result

def main():
    torch.set_num_threads(1);m=P.Model();ck=torch.load(OUT/'model.pt',weights_only=False);m.load_state_dict(ck['model']);m.eval()
    data=B.simulate(2048,96005)
    preds={'previous':B.predict(m.base,data['y']),'precision':P.predict(m,data['y'])}
    results={k:metrics(p,data['beta']) for k,p in preds.items()}
    (OUT/'confirmation.json').write_text(json.dumps({'seed':96005,'curves':2048,'selected_epoch':ck['epoch'],
        'model_frozen_before_generation':True,'results':results},indent=2))
    print(json.dumps(results,indent=2),flush=True)
    with (OUT/'REPORT.md').open('a') as f:f.write('\n## Independent confirmation of the frozen model\n\nAnother 2048 new curves (96005); the model no longer changes, and they are not used to choose a model or adjust intervals.\n\n```json\n'+json.dumps(results,indent=2)+'\n```\n')

if __name__=='__main__':main()

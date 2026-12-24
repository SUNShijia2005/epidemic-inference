"""Attribute interval mismatch against MCMC posterior mass, not truth labels."""
import json,hashlib
from pathlib import Path
import numpy as np
import torch
import brownian_precision_vae as P
import brownian_beta_vae as B
OUT=Path('results_brownian/mcmc/reference')

def main():
    torch.set_num_threads(1)
    records=json.loads((OUT/'diagnostics.json').read_text())
    passed=np.array([r['passed'] for r in records]);w=np.load(OUT/'samples.npz')['w'].astype(float)
    logs=B.LOG_INITIAL+.25*w[...,:1]+np.concatenate([np.zeros_like(w[...,:1]),.05*w[...,1:].cumsum(-1)],-1)
    logs=logs.reshape(-1,20,120)
    model=P.Model();model.load_state_dict(torch.load('results_brownian/precision/model.pt',weights_only=False)['model']);model.eval()
    y=torch.tensor(np.load(OUT/'observations.npy'))
    with torch.no_grad():
        mu,L=model(y);cov=torch.cholesky_inverse(L);logcov=(model.A@cov@model.A.T).numpy()
    vmean=B.log_path(mu).detach().numpy();vsd=np.sqrt(np.diagonal(logcov,axis1=-2,axis2=-1))
    mmean=logs.mean(0);msd=logs.std(0,ddof=1);q=1.644853627
    combinations={'original_vae':(vmean,vsd),'reference_center_only':(mmean,vsd),
        'reference_sd_only':(vmean,msd),'reference_center_and_sd':(mmean,msd)}
    result={}
    for name,(center,sd) in combinations.items():
        mass=(np.abs(logs-center)<=q*sd).mean(0)
        result[name]={'mean_reference_posterior_mass':float(mass[passed].mean()),
            'mass_by_30days':[float(mass[passed,i:i+30].mean()) for i in range(0,120,30)]}
    correlations={}
    for lag in [1,7,30]:
        vaecorr=np.diagonal(logcov,offset=lag,axis1=-2,axis2=-1)/(vsd[:,:-lag]*vsd[:,lag:])
        centered=logs-mmean
        mcov=(centered[:,:,:-lag]*centered[:,:,lag:]).sum(0)/(len(logs)-1)
        mcorr=mcov/(msd[:,:-lag]*msd[:,lag:])
        correlations[str(lag)]={'vae_mean':float(vaecorr[passed].mean()),'mcmc_mean':float(mcorr[passed].mean()),
            'mean_abs_difference':float(np.abs(vaecorr[passed]-mcorr[passed]).mean())}
    summary={'posterior_mass_without_truth':result,'log_beta_correlation':correlations,
        'median_log_sd_ratio_by_30days':[float(np.median((vsd/msd)[passed,i:i+30])) for i in range(0,120,30)],
        'rms_mean_offset_in_reference_sd_by_30days':[float(np.sqrt(np.mean(((vmean-mmean)/msd)[passed,i:i+30]**2))) for i in range(0,120,30)],
        'interpretation':'Diagnostic moment swaps only, not a deployable VAE improvement; truth not read by this analysis.'}
    (OUT/'attribution.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
    protocol=json.loads((OUT/'protocol.json').read_text())
    protocol['checkpoint_sha256']=hashlib.sha256(Path('results_brownian/precision/model.pt').read_bytes()).hexdigest()
    protocol['observation_sha256']=hashlib.sha256((OUT/'observations.npy').read_bytes()).hexdigest()
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    with (OUT/'REPORT.md').open('a') as f:
        f.write('\n## 不使用真实beta的中心/尺度归因\n\n直接计算VAE区间包含多少MCMC参考后验样本；随后只在诊断中替换中心、只替换标准差、或同时替换，比较参考后验质量。这里没有读取真实beta，没有训练或修改VAE。不能把这些参考矩替换视为一次编码器推断的改进。\n\n```json\n'+json.dumps(summary,indent=2)+'\n```\n')

if __name__=='__main__':main()

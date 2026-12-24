"""Per-day split conformal intervals across independent simulated epidemics.
These are calibrated marginal coverage sets, NOT VAE posterior credible intervals.
"""
import hashlib,json,math
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import brownian_beta_vae as B
import brownian_precision_vae as P
OUT=Path('results_brownian/precision')

def log_stats(p):
    return (p['beta_hi90'].log()+p['beta_lo90'].log())/2,(p['beta_hi90'].log()-p['beta_lo90'].log())/(2*1.644853627)

def fit_quantiles(p,truth,level=.9):
    lm,sd=log_stats(p);scores=(truth.log()-lm).abs()/sd
    n=len(scores);k=math.ceil((n+1)*level)
    if k>n:return torch.full((120,),float('inf'))
    return scores.kthvalue(k,dim=0).values

def apply(p,q):
    lm,sd=log_stats(p)
    return {'beta_mean':p['beta_mean'],'beta_lo90':(lm-q*sd).exp(),'beta_hi90':(lm+q*sd).exp()}

def main():
    target=OUT/'calibration.json'
    if target.exists():raise FileExistsError(target)
    torch.set_num_threads(1);checkpoint=OUT/'model.pt'
    model=P.Model();model.load_state_dict(torch.load(checkpoint,weights_only=False)['model']);model.eval()
    cal=B.simulate(2048,96006);q=fit_quantiles(P.predict(model,cal['y']),cal['beta'])
    metadata={'method':'per-day split conformal, absolute standardized log error','nominal':.9,
        'calibration_seed':96006,'calibration_curves':2048,'order_statistic':math.ceil(2049*.9),
        'q':q.tolist(),'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'uses_simulated_beta_truth_for_calibration':True,'posterior_credible_interval':False,
        'guarantee_scope':'each fixed day, marginal across exchangeable epidemic curves; not simultaneous, not conditional per curve, not real-data guarantee'}
    target.write_text(json.dumps(metadata,indent=2))
    # Freeze calibration before generating the final test set.
    test=B.simulate(4096,96007);raw=P.predict(model,test['y']);corrected=apply(raw,q)
    predictions={'previous':B.predict(model.base,test['y']),'raw_precision':raw,'calibrated':corrected}
    results={};truth=test['beta'];rng=np.random.default_rng(96008);boot=rng.integers(0,len(truth),(500,len(truth)))
    for name,p in predictions.items():
        coverage=((truth>=p['beta_lo90'])&(truth<=p['beta_hi90'])).float()
        results[name]={'coverage90':coverage.mean().item(),'width90':(p['beta_hi90']-p['beta_lo90']).mean().item(),
            'rmse':(truth-p['beta_mean']).square().mean().sqrt().item(),
            'coverage95_ci':np.quantile(coverage.mean(1).numpy()[boot].mean(1),[.025,.975]).tolist(),
            'coverage_by_30days':[coverage[:,i:i+30].mean().item() for i in range(0,120,30)],
            'coverage_by_day':coverage.mean(0).tolist()}
    (OUT/'calibration_test.json').write_text(json.dumps({'test_seed':96007,'curves':4096,'results':results},indent=2))
    np.savez_compressed(OUT/'calibrated_examples.npz',truth=truth[:6].numpy(),y=test['y'][:6].numpy(),
        raw_lo=raw['beta_lo90'][:6].numpy(),raw_hi=raw['beta_hi90'][:6].numpy(),**{k:v[:6].numpy() for k,v in corrected.items()})
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for name,r in results.items():axes[0].plot(r['coverage_by_day'],label=name)
    axes[0].axhline(.9,color='black',ls='--');axes[0].set(xlabel='Day',ylabel='Coverage',ylim=(.4,1),title='Frozen calibration: 4096 new curves');axes[0].legend()
    axes[1].plot(q.numpy()/1.644853627);axes[1].axhline(1,color='black',ls='--');axes[1].set(xlabel='Day',ylabel='Log interval half-width multiplier',title='Learned from separate calibration set')
    fig.tight_layout();fig.savefig(OUT/'calibration.png',dpi=160);plt.close(fig)
    print(json.dumps({k:{j:v for j,v in r.items() if j!='coverage_by_day'} for k,r in results.items()},indent=2),flush=True)
    rows='\n'.join(f"|{k}|{r['coverage90']:.2%}|{r['width90']:.5f}|{r['rmse']:.5f}|" for k,r in results.items())
    with (OUT/'REPORT.md').open('a') as f:f.write(f'''\n## 独立模拟校准：解决覆盖区间，不等于修好后验\n\n模型冻结后，使用2048条独立校准曲线（96006）的真实模拟 β。每个固定日分别计算绝对标准化 log误差，取第 ceil((2048+1)×0.9)=1845 个顺序统计量 q_t。区间为 exp(log中心 ± q_t×log标准差)。不混合不同天当作独立样本；独立单位为流行曲线。校准系数先落盘，再生成4096条最终测试曲线（96007）。\n\n|方法|逐日90%覆盖率|平均宽度|β RMSE|\n|---|---:|---:|---:|\n{rows}\n\n该方法为逐日 split conformal 校准：在校准曲线与新曲线可交换时，对每个固定日给出跨曲线的边际覆盖保证；不保证整条轨迹同时覆盖，不保证给定某条病例的条件覆盖，更不能将同模拟机制的结果直接推广到真实数据。校准明确使用了模拟 β 真值；VAE训练仍然未用 β 标签。区间不是后验可信区间，也没有修改后验分布或点估计。该校准器以SHA256绑定指定模型，不能跨模型复用。\n\n方法参考：[Angelopoulos & Bates, A Gentle Introduction to Conformal Prediction](https://arxiv.org/abs/2107.07511)。\n''')

if __name__=='__main__':main()

"""Post-hoc reference comparison only. Does not read beta truth or calibrators."""
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import brownian_beta_vae as B
from refine_brownian_posterior import OUT,OBS,Local,score
REF=Path('results_brownian/mcmc/reference')

def main():
    torch.set_num_threads(1)
    gate=json.loads((REF/'diagnostics.json').read_text())
    accepted=np.array([r['passed'] for r in gate]);y=np.load(OBS)
    w=np.load(REF/'samples.npz')['w'].astype(float)
    logs=B.LOG_INITIAL+.25*w[...,:1]+np.concatenate([np.zeros_like(w[...,:1]),.05*w[...,1:].cumsum(-1)],-1)
    logs=logs.reshape(-1,20,120);mm=logs.mean(0);ms=logs.std(0,ddof=1)
    A=torch.tril(torch.ones(120,120,dtype=torch.float64))*.05;A[:,0]=.25
    result={};predictions={};details={}
    for name in ['initial','mean_only','mean_and_precision']:
        ck=torch.load(OUT/(name+'.pt'),weights_only=False)
        local=Local(ck['mu'],ck['U']);local.eval()
        with torch.no_grad():
            mu,L=local();cov=A@torch.cholesky_inverse(L)@A.T
            lm=B.log_path(mu).numpy();sd=cov.diagonal(dim1=-2,dim2=-1).sqrt().numpy()
            # Independent MC stream, unused in optimization or checkpoint selection.
            val,se=score(local,y,seed=111004)
        mass=(np.abs(logs-lm)<=1.644853627*sd).mean(0)
        center=((lm-mm)/ms)**2
        percase=[]
        for i in range(20):
            percase.append({'case':i+1,'reference_passed':bool(accepted[i]),'posterior_mass':float(mass[i].mean()),
                'center_rms_in_reference_sd':float(np.sqrt(center[i].mean())),
                'median_log_sd_ratio':float(np.median(sd[i]/ms[i])),
                'negative_elbo':val[i].item(),'negative_elbo_mc_se':se[i].item(),
                'selected_step':int(ck.get('chosen_step',torch.zeros(20))[i])})
        corrs={}
        for lag in [1,7,30]:
            localcorr=np.diagonal(cov.numpy(),offset=lag,axis1=-2,axis2=-1)/(sd[:,:-lag]*sd[:,lag:])
            z=logs-mm
            mcorr=(z[:,:,:-lag]*z[:,:,lag:]).sum(0)/(len(logs)-1)/(ms[:,:-lag]*ms[:,lag:])
            corrs[str(lag)]=float(np.abs(localcorr[accepted]-mcorr[accepted]).mean())
        result[name]={'reference_posterior_mass':float(mass[accepted].mean()),
            'mass_by_30days':[float(mass[accepted,i:i+30].mean()) for i in range(0,120,30)],
            'center_rms_in_reference_sd':float(np.sqrt(center[accepted].mean())),
            'median_log_sd_ratio':float(np.median((sd/ms)[accepted])),
            'mean_negative_elbo':val[accepted].mean().item(),
            'correlation_mean_abs_difference':corrs,
            'cases_mass_below_85pct':sum(c['posterior_mass']<.85 for c in percase if c['reference_passed'])}
        details[name]=percase
        predictions[name]={'mean':np.exp(lm+.5*sd**2),'lo':np.exp(lm-1.644853627*sd),'hi':np.exp(lm+1.644853627*sd),'logmean':lm,'logsd':sd}
    (OUT/'comparison.json').write_text(json.dumps(result,indent=2));(OUT/'per_case.json').write_text(json.dumps(details,indent=2))
    print(json.dumps(result,indent=2),flush=True)
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    refmean=np.exp(logs).mean(0);refl,refr=np.exp(np.quantile(logs,[.05,.95],axis=0))
    for i,ax in enumerate(axes.flat):
        ax.plot(refmean[i],color='black',label='MCMC reference');ax.fill_between(np.arange(120),refl[i],refr[i],color='grey',alpha=.18)
        ax.plot(predictions['initial']['mean'][i],color='tab:orange',ls='--',label='Encoder only')
        p=predictions['mean_and_precision'];ax.plot(p['mean'][i],color='tab:blue',label='Local observation ELBO')
        ax.fill_between(np.arange(120),p['lo'][i],p['hi'][i],alpha=.18)
        ax.set(title=f'Case {i+1}',xlabel='Day',ylabel='Beta')
    axes.flat[0].legend(fontsize=7);fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
    np.savez_compressed(OUT/'predictions.npz',**{name+'_'+k:v for name,p in predictions.items() for k,v in p.items()})
    rows='\n'.join(f"|{name}|{r['mean_negative_elbo']:.3f}|{r['reference_posterior_mass']:.2%}|{r['center_rms_in_reference_sd']:.3f}|{r['median_log_sd_ratio']:.3f}|" for name,r in result.items())
    (OUT/'REPORT.md').write_text(f'''# 同一后验形式下的逐病例ELBO优化

固定已有20条病例，不读取真实β，不读取校准器。训练仅由病例负二项似然和Brownian标准正态增量先验构成；MCMC样本仅在所有优化结束后用于比较，既不是教师也不是选模标准。

对照：原始编码器；仅优化后验均值；同时优化均值和秩24精度矩阵。分布始终为 N(mu,(I+UUᵀ)^(-1))，U有24列，未增加后验表达能力。每病例有独立参数、无共享训练参数。两组各1500步、每步32个对偶样本；均值使用初始后验尺度预条件，优化目标仍是普通ELBO。

每病例只按观测ELBO在0/500/1000/1500步中选取；使用独立Monte Carlo流评分。最终报告另用未参与选模的抽样流评价。似然值与自定义反向梯度都已与PyTorch原模型核对。20条MCMC参考均通过既定收敛检查。

|方法|平均负ELBO↓|区间包含的参考后验概率|中心偏差/参考标准差(RMS)↓|log标准差比(中位数)|
|---|---:|---:|---:|---:|
{rows}

这里的概率是区间包含多少MCMC参考后验样本，不是真实β的覆盖率；没有读取真实β。图固定展示前6例，黑色为MCMC、橙色为原始编码器、蓝色为联合局部优化。分时段、时间相关性和逐病例结果见comparison.json及per_case.json。

局部优化需要每条新病例额外迭代，不等于一次编码器推断已改进。本轮不证明全局最优或总体校准，也不构成独立新病例测试。若同一后验形式在局部优化后更接近参考，支持编码器摊销推断尚有差距；剩余差距仍可能来自优化误差、受限后验形式和Monte Carlo误差。\n''')

if __name__=='__main__':main()

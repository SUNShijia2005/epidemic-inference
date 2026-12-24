"""Validation-only selection then one fresh paired test; never fits on test truth."""
import json,hashlib
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import brownian_joint_curved as J
import brownian_joint_conditional as C
from evaluate_brownian_joint_upgrade import metrics

@torch.no_grad()
def main():
 torch.set_num_threads(1);root=Path('results_brownian/joint_conditional_20261013')
 if (root/'metrics.json').exists():raise FileExistsError('Evaluation already completed')
 paths={'original':Path('results_brownian/joint_end_to_end_20261012/joint/model.pt'),'continued':root/'continued/model.pt','conditional':root/'conditional/model.pt'}
 models={};scores={};hashes={};yv=J.simulate(512,720001)['y']
 for name,path in paths.items():
  if name!='original':assert (path.parent/'selection.json').exists()
  backend=C if name=='conditional' else J
  m=backend.Model();m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval();models[name]=m
  hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
  with torch.random.fork_rng():
   torch.manual_seed(720003);scores[name]=sum(backend.objective(m,b,256).item()*len(b) for b in yv.split(16))/len(yv)
 # Counts-only numerical checks before any test truths are generated.
 small=yv[:16];p128=C.predict(models['conditional'],small,128);p256=C.predict(models['conditional'],small,256)
 numerical={'marginal_max_relative_change_128_256':max(float(((p128[k]-p256[k]).abs()/p256[k].abs().clamp_min(1e-8)).max()) for k in ['beta_mean','beta_lo90','beta_hi90'])}
 assert numerical['marginal_max_relative_change_128_256']<.005,numerical
 (root/'numerical_validation.json').write_text(json.dumps(numerical,indent=2))
 winner=min(scores,key=scores.get)
 selection={'winner':winner,'scores':scores,'hashes':hashes,'test_generated':False,'test_seed':730001,'size':2048}
 (root/'final_selection.json').write_text(json.dumps(selection,indent=2));print('selection',selection,flush=True)
 data=J.simulate(2048,730001);boot=np.random.default_rng(730002).integers(0,2048,(1000,2048));results={};pred={}
 for name,m in models.items():
  backend=C if name=='conditional' else J
  p=backend.predict(m,data['y']);pred[name]=p;results[name]=metrics(data,p,boot)
  np.savez_compressed(root/(name+'_predictions.npz'),**{k:v.numpy() for k,v in p.items()});print(name,results[name],flush=True)
 results['paired_changes']={}
 for name in ['continued','conditional']:
  rr={}
  for par in ['alpha','beta']:
   old=((pred['original'][par+'_mean']-data[par])**2).reshape(2048,-1).mean(1).numpy()
   new=((pred[name][par+'_mean']-data[par])**2).reshape(2048,-1).mean(1).numpy()
   d=np.sqrt(new[boot].mean(1))-np.sqrt(old[boot].mean(1))
   rr[par]={'rmse_change95_ci':np.quantile(d,[.025,.975]).tolist()}
  results['paired_changes'][name]=rr
 (root/'metrics.json').write_text(json.dumps(results,indent=2));np.savez_compressed(root/'test_data.npz',**{k:data[k].numpy() for k in ['y','alpha','beta']})
 selection['test_generated']=True;(root/'evaluation_record.json').write_text(json.dumps(selection,indent=2))
 fig,axs=plt.subplots(2,3,figsize=(13,8));fig.subplots_adjust(top=.87,hspace=.42)
 for ax,name in zip(axs[0],paths):
  a=data['alpha'].numpy();ax.scatter(a,pred[name]['alpha_mean'],s=4,alpha=.15,color='#168b97');ax.plot([a.min(),a.max()],[a.min(),a.max()],'k--');r=results[name]['alpha']
  ax.set(title=f'{name}: alpha RMSE {r["rmse"]:.4f}\n90% coverage {r["coverage90"]:.1%}',xlabel='True alpha',ylabel='Estimated alpha')
 for i,ax in enumerate(axs[1]):
  ax.plot(data['beta'][i],color='black',label='Truth');ax.plot(pred['original']['beta_mean'][i],color='#b85c1b',ls='--',label='Original VAE')
  p=pred[winner];ax.plot(p['beta_mean'][i],color='#168b97',label=f'Selected: {winner}');ax.fill_between(np.arange(120),p['beta_lo90'][i],p['beta_hi90'][i],alpha=.2,color='#168b97');ax.set(title=f'Fixed test case {i+1}',xlabel='Day',ylabel='Beta(t)')
 axs[1,0].legend(fontsize=8);fig.suptitle('Alpha-dependent uncertainty: 2,048 new held-out epidemics',weight='bold',fontsize=16);fig.savefig(root/'comparison.png',dpi=160);plt.close(fig)
 rows=[]
 for name in paths:
  for par in ['alpha','beta']:
   r=results[name][par];rows.append(f'|{name}|{par}|{r["rmse"]:.5f}|{r["coverage90"]:.2%}|{r["mean_interval_width"]:.5f}|{r["interval_score90"]:.5f}|')
 report="""# β(t) 与未知 α：随 α 改变的条件协方差

本轮新后验保留原来的 α–β 二次均值关系，并允许给定 α 时 log β 轨迹的剩余不确定性随 α 改变。标准化 α 为 z，每天的条件残差乘 exp(s_t(y) tanh(z))；s_t 由观测病例网络输出且限制在 ±0.5。该变换可逆，计算相应雅可比；KL 的新项用 32 点高斯积分计算，并通过独立 Monte Carlo 与 128 点积分检查。传播模型、先验、病例噪声、ELBO 权重和区间分位数均不改变。

## 公平对照

original 是前一轮默认联合训练模型；continued 使用原结构继续训练；conditional 为新后验。两训练组预算相同：120 轮，每轮 1024 条新模拟病例，32 个似然样本，均端到端训练。训练种子 710000–710119，验证种子 720001。输入仅病例，不使用真实参数、隐藏状态、无噪声均值、参考后验教师或区间校准。没有逐病例优化，仍是整段病例的回顾性推断。

先通过验证病例 ELBO 选各组 checkpoint，再用 256 抽样验证目标选择最终版本；锁定哈希后才生成种子 730001 的 2048 条新测试疫情。真值仅用于评价和图。

## 同一新测试集

|版本|参数|RMSE↓|90%区间覆盖|平均区间宽度|区间评分↓|
|---|---|---:|---:|---:|---:|
"""+'\n'.join(rows)+f"\n\n验证负 ELBO：{scores}；选中 **{winner}**。\n\n数值积分检查：{numerical}。覆盖率 bootstrap 按整条疫情计算，β 为逐日边际覆盖，不是同时覆盖。配对 RMSE 变化置信区间见 metrics.json。单训练种子、同机制模拟的结果不能直接代表真实疫情性能。图固定展示前 3 个测试病例。\n"
 (root/'REPORT.md').write_text(report)
if __name__=='__main__':main()

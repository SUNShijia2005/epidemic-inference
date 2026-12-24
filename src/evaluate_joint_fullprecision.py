"""Validation-only selection then one fresh paired test; never fits on test truth."""
import json,hashlib
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import brownian_joint_conditional as J
import brownian_joint_fullprecision as C
from evaluate_brownian_joint_upgrade import metrics

@torch.no_grad()
def main():
 torch.set_num_threads(1);root=Path('results_brownian/joint_fullprecision_20261013')
 if (root/'metrics.json').exists():raise FileExistsError('Evaluation already completed')
 paths={'original':Path('results_brownian/joint_conditional_20261013/conditional/model.pt'),'continued':root/'continued/model.pt','fullprecision':root/'fullprecision/model.pt'}
 models={};scores={};hashes={};yv=J.J.simulate(512,1120001)['y']
 for name,path in paths.items():
  if name!='original':assert (path.parent/'selection.json').exists()
  backend=C if name=='fullprecision' else J
  m=backend.Model();m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval();models[name]=m
  hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
  with torch.random.fork_rng():
   torch.manual_seed(1120003);scores[name]=sum(backend.objective(m,b,256).item()*len(b) for b in yv.split(16))/len(yv)
 # Counts-only numerical checks before any test truths are generated.
 small=yv[:16];p128=C.predict(models['fullprecision'],small,128);p256=C.predict(models['fullprecision'],small,256)
 numerical={'marginal_max_relative_change_128_256':max(float(((p128[k]-p256[k]).abs()/p256[k].abs().clamp_min(1e-8)).max()) for k in ['beta_mean','beta_lo90','beta_hi90'])}
 assert numerical['marginal_max_relative_change_128_256']<.005,numerical
 (root/'numerical_validation.json').write_text(json.dumps(numerical,indent=2))
 winner=min(scores,key=scores.get)
 selection={'winner':winner,'scores':scores,'hashes':hashes,'test_generated':False,'test_seed':1130001,'size':2048}
 (root/'final_selection.json').write_text(json.dumps(selection,indent=2));print('selection',selection,flush=True)
 data=J.J.simulate(2048,1130001);boot=np.random.default_rng(1130002).integers(0,2048,(1000,2048));results={};pred={}
 for name,m in models.items():
  backend=C if name=='fullprecision' else J
  p=backend.predict(m,data['y']);pred[name]=p;results[name]=metrics(data,p,boot)
  np.savez_compressed(root/(name+'_predictions.npz'),**{k:v.numpy() for k,v in p.items()});print(name,results[name],flush=True)
 results['paired_changes']={}
 for name in ['continued','fullprecision']:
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
 axs[1,0].legend(fontsize=8);fig.suptitle('Full joint precision: 2,048 new held-out epidemics',weight='bold',fontsize=16);fig.savefig(root/'comparison.png',dpi=160);plt.close(fig)
 rows=[]
 for name in paths:
  for par in ['alpha','beta']:
   r=results[name][par];rows.append(f'|{name}|{par}|{r["rmse"]:.5f}|{r["coverage90"]:.2%}|{r["mean_interval_width"]:.5f}|{r["interval_score90"]:.5f}|')
 report="""# 原VAE：完整联合精度矩阵修正

本轮直接改变单次前向VAE的后验结构，不使用预测后的重要性采样或MCMC修正。新增病例网络输出121维下三角矩阵B，对角线为正，L_new=L_old B，保持精度矩阵正定，允许原低秩参数化之外的α与整段β协方差修正。B从单位阵开始，初始输出与原模型一致。现有非线性后验变换、生成模型、先验、病例噪声和普通观测ELBO不变。

两训练组均从同一当前模型出发，100轮，每轮1024条新病例，32个似然样本。continued为原结构继续训练；fullprecision为新结构。两组有相同数据量和ELBO训练步数，新结构每步额外矩阵计算，墙钟时间见history.json。没有参数真值、参考后验、标签校准或预测时优化。

训练种子1110000–1110099，验证种子1120001。各组按验证ELBO选权重，再以256抽样验证比较冻结选模与哈希，之后生成种子1130001的2048条新测试疫情。真实参数只用于最后评价。预测仍是单次网络前向加确定性分位数积分。

|版本|参数|RMSE↓|90%区间覆盖|平均区间宽度|区间评分↓|
|---|---|---:|---:|---:|---:|
"""+'\n'.join(rows)+f"\n\n验证负ELBO：{scores}；选中 **{winner}**。数值积分检查：{numerical}。单训练种子、同机制模拟，覆盖率按整条疫情bootstrap；β为逐日边际覆盖。不能把本结果与之前额外重要性采样的成绩混称为同一种预测方法。\n"
 (root/'REPORT.md').write_text(report)
if __name__=='__main__':main()

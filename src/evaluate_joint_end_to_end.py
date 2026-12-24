"""Validation-only selection then one fresh paired test; never fits on test truth."""
import json,hashlib
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import brownian_joint_curved as J
from evaluate_brownian_joint_upgrade import metrics

@torch.no_grad()
def main():
 torch.set_num_threads(1);root=Path('results_brownian/joint_end_to_end_20261012')
 if (root/'metrics.json').exists():raise FileExistsError('Evaluation already completed')
 paths={'original':Path('results_brownian/joint_alpha_curved/model.pt'),'heads':root/'heads/model.pt','joint':root/'joint/model.pt'}
 models={};scores={};hashes={};yv=J.simulate(512,620001)['y']
 for name,path in paths.items():
  if name!='original':assert (path.parent/'selection.json').exists()
  m=J.Model();m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval();models[name]=m
  hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
  with torch.random.fork_rng():
   torch.manual_seed(620003);scores[name]=sum(J.objective(m,b,256).item()*len(b) for b in yv.split(16))/len(yv)
 winner=min(scores,key=scores.get)
 selection={'winner':winner,'scores':scores,'hashes':hashes,'test_generated':False,'test_seed':630001,'size':2048}
 (root/'final_selection.json').write_text(json.dumps(selection,indent=2));print('selection',selection,flush=True)
 data=J.simulate(2048,630001);boot=np.random.default_rng(630002).integers(0,2048,(1000,2048));results={};pred={}
 for name,m in models.items():
  p=J.predict(m,data['y']);pred[name]=p;results[name]=metrics(data,p,boot)
  np.savez_compressed(root/(name+'_predictions.npz'),**{k:v.numpy() for k,v in p.items()});print(name,results[name],flush=True)
 results['paired_changes']={}
 for name in ['heads','joint']:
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
 axs[1,0].legend(fontsize=8);fig.suptitle('Counts-only joint encoder training: 2,048 new held-out epidemics',weight='bold',fontsize=16);fig.savefig(root/'comparison.png',dpi=160);plt.close(fig)
 rows=[]
 for name in paths:
  for par in ['alpha','beta']:
   r=results[name][par];rows.append(f'|{name}|{par}|{r["rmse"]:.5f}|{r["coverage90"]:.2%}|{r["mean_interval_width"]:.5f}|{r["interval_score90"]:.5f}|')
 report='''# β(t) 与未知 α：编码器联合训练

本轮实际修改 VAE 训练。原模型的两层历史编码器一直冻结，且前向过程中显式断开梯度。本轮通过默认关闭的 joint_training 开关允许梯度通过这两层，再使用较小学习率联合训练。预测计算和后验族不变；旧 checkpoint 行为不变。

## 公平对照与信息隔离

original 为冻结的现有模型；heads 为同一原模型继续训练但保持历史层冻结；joint 为允许历史编码器联合训练。两训练组都从同一权重出发、使用相同新病例及随机种子，每轮 1024 条，共 80 轮，32 个似然样本；生成模型、先验、普通 ELBO、区间分位数不变。输入仅 120 天观测病例，不提供真实 α/β、隐藏状态、无噪声病例均值、数值后验或真值校准。没有逐病例优化。

新训练种子 610000–610079；验证病例种子 620001。每组按验证 ELBO 选 checkpoint（包括 epoch 0），再使用 256 抽样验证 ELBO 在三组中选择，冻结哈希后才生成测试种子 630001 的 2048 条病例。真值仅用于本脚本评价和绘图。

## 新测试集

|版本|参数|RMSE↓|90%区间覆盖|平均区间宽度|区间评分↓|
|---|---|---:|---:|---:|---:|
'''+ '\n'.join(rows)+f'\n\n验证负 ELBO：{scores}。验证选中 **{winner}**。\n\n覆盖率 bootstrap 按整条疫情重采样，β 为逐日边际覆盖，不是整条轨迹同时覆盖。配对 RMSE 变化置信区间及分时段覆盖见 metrics.json。只有一个训练种子，模拟机制与训练相同，不能据此声称真实疫情性能。图固定展示前 3 条测试 β 曲线。\n'
 (root/'REPORT.md').write_text(report)
if __name__=='__main__':main()

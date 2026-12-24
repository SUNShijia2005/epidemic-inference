"""Build the alpha diagnostic figure and report from saved experimental results."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch

P=Path('results_alpha')
def read(name):return json.loads((P/name).read_text())
base=read('diagnostic.json')
matched=read('refined_long.json')
hybrid=read('refined_hybrid_long.json')
validation=read('refined_validation.json')
grid=(base.get('grid_validation') or base['grid'])[-1]

def row(label,metric):
 return f"| {label} | {metric['corr']:.3f} | {metric['rmse']:.4f} | {metric['bias']:+.4f} | {metric['cover90']:.1%} |"

md='''# α 参数恢复：同模型对照与后验优化

## 实验设计

这是新增的两参数诊断，不是先前两个 Colab 的重新运行。
仅推断 β、α；ρ 已知且固定为 0.10，k 已知且固定为 10。生成器与纯 SIR decoder 共用同一 SIR 函数、先验和负二项观测形式。人口 100,000，初始感染 20，观测 120 天。

训练 2,000 条、验证 300 条、测试 200 条模拟曲线，60 轮普通 ELBO。纯 SIR 和 Hybrid 使用同一数据划分。Hybrid 保留神经网络对 β(t) 的修正（强度 0.5，4 维残差），因此它不属于严格同模型对照。

后验优化：从 encoder 输出初始化每条曲线的高斯后验参数，以相同的 ELBO 更新这些参数；冻结所有模型权重。使用 32 个 Monte Carlo 样本、1,200 步优化。Hybrid 同时优化残差后验。真实参数没有进入优化，只在最后用于评价。

## α：相同测试曲线上的结果

| 方法 | 相关系数 | RMSE | 偏差 | 90% 区间覆盖率 |
|---|---:|---:|---:|---:|
'''
md+='\n'.join([row('纯 SIR：encoder 直接输出',matched['before']['alpha']),row('纯 SIR：逐曲线后验优化',matched['after']['alpha']),row('纯 SIR：数值网格参考',grid['metrics']['alpha']),row('Hybrid：encoder 直接输出',hybrid['before']['alpha']),row('Hybrid：逐曲线后验优化',hybrid['after']['alpha'])])
md+='''

网格使用 constant SIR，不能作为 Hybrid 的完整后验参考。相同优化步数不代表两种模型已达到相同程度的收敛。

## 独立评估数据

固定已有纯 SIR 模型和 1,200 步优化设置，用新种子 202 生成另 200 条曲线，不重新训练。这批数据不用于选择模型或优化步数。

| 方法 | 相关系数 | RMSE | 偏差 | 90% 区间覆盖率 |
|---|---:|---:|---:|---:|
'''
md+='\n'.join([row('encoder 直接输出',validation['before']['alpha']),row('逐曲线后验优化',validation['after']['alpha'])])
md+='''

## 数值参考验证

网格从 201×201、范围 ±4 个先验标准差起，逐步加密并扩展到 901×901、范围 ±6。
'''
md+=f"最终边界最大后验质量为 {grid['max_boundary_mass']:.2g}；相对前一网格，β、α、R₀ 后验均值的最大绝对变化为 {grid['max_mean_change']:.2g}。完整检查保存在 diagnostic.json。\n"
md+='''
## 结论与限制

- 这个小规模训练得到的 encoder 没有充分逼近同模型后验。保持生成模型不变，仅优化后验就能显著改善 α 恢复，说明推断近似误差是本次实验的重要来源。
- 同模型不等于每条有噪声曲线的后验均值都等于真值；网格参考仍有误差。其相关性不是理论上限。
- 固定 ρ、k 是额外已知信息，结论不能直接套回原来的三参数 Colab，也没有证明“未知 ρ 是所有旧误差的原因”。
- 逐曲线后验优化增加推断成本；当前改善不能表述为 encoder 单次输出的性能。还需研究怎样让 encoder 本身更接近这个后验。
- 当前是单个训练种子的小规模诊断；独立数据检查不是多次独立训练的重复实验。覆盖率估计基于 200 条曲线，仍有抽样波动。
- 不应仅凭相关性决定模型合格；应同时检查 RMSE、偏差、覆盖率和后验形状。

## 文件和复现

```bash
/opt/anaconda3/envs/epidemic/bin/python experiment_alpha.py
/opt/anaconda3/envs/epidemic/bin/python refine_alpha.py --steps 1200 --out results_alpha/refined_long
/opt/anaconda3/envs/epidemic/bin/python refine_alpha.py --checkpoint results_alpha/diagnostic_hybrid.pt --steps 1200 --out results_alpha/refined_hybrid_long
/opt/anaconda3/envs/epidemic/bin/python refine_alpha.py --eval_seed 202 --steps 1200 --out results_alpha/refined_validation
/opt/anaconda3/envs/epidemic/bin/python summarize_alpha.py
```

每组模型、评估样本和指标均保存在 results_alpha/。早期 400/600 步探索结果也保留，不能与上表 1,200 步结果混用。原 Colab 对齐代码和 Notebook 保持不变。本轮没有推送 GitHub。

![Alpha recovery](alpha_recovery.png)
'''
(P/'REPORT.md').write_text(md)
# Three visual comparisons under exactly the same matched model/data.
before=np.load(P/'diagnostic_matched_evaluation.npz')
after=np.load(P/'refined_long_evaluation.npz')
gridpath=P/'grid_reference.pt'
if not gridpath.exists():gridpath=P/'diagnostic_grid_reference.pt'
gm=torch.load(gridpath,map_location='cpu',weights_only=False)['mean'].numpy()
truth=before['truth'][:,1]
estimates=[before['draws'][:,:,1].mean(0),after['draws'][:,:,1].mean(0),gm[:,1]]
labels=['Encoder only','Encoder + posterior refinement','Numerical posterior reference']
fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
lo=min(truth.min(),*(e.min() for e in estimates))-.005
hi=max(truth.max(),*(e.max() for e in estimates))+.005
for ax,est,label in zip(axes,estimates,labels):
 ax.scatter(truth,est,s=15,alpha=.65,color='#287c8e',edgecolors='none')
 ax.plot([lo,hi],[lo,hi],'--',color='#888',lw=1)
 ax.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='True alpha (per day)',ylabel='Posterior mean alpha (per day)')
 ax.set_aspect('equal');ax.set_title(label+'\n'+f'r = {np.corrcoef(truth,est)[0,1]:.3f}',fontsize=10)
fig.suptitle('Same SIR model, same 200 outbreaks; known reporting multiplier and dispersion',fontsize=12)
fig.savefig(P/'alpha_recovery.png',dpi=160);plt.close(fig)
print(P/'REPORT.md')

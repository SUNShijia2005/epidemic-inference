"""Report frozen single-pass encoder test results without fitting anything."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

p=Path('results_encoder/direct');r=json.loads((p/'evaluation.json').read_text())
d=np.load(p/'test_predictions.npz')
fig,axes=plt.subplots(2,2,figsize=(9,8),layout='constrained')
for j,name in enumerate(['beta','alpha']):
    truth=d['truth'][:,j];pred=d['encoder_mean'][:,j];grid=d['grid_mean'][:,j]
    for i,x in enumerate([truth,grid]):
        ax=axes[i,j];low=min(x.min(),pred.min());high=max(x.max(),pred.max())
        ax.scatter(x,pred,s=12,alpha=.5,color='#246f91',edgecolors='none')
        ax.plot([low,high],[low,high],'--',color='#999',lw=1)
        ax.set_xlabel(('True ' if i==0 else 'Grid posterior mean ')+name+' (per day)')
        ax.set_ylabel('Encoder posterior mean (per day)')
        ax.set_title((name+f": r={r['metrics'][name]['corr']:.3f}, coverage={r['metrics'][name]['cover90']:.1%}") if i==0 else 'Agreement with numerical reference',fontsize=10)
        ax.set_aspect('equal',adjustable='box')
fig.suptitle('Single-pass encoder on 500 untouched test outbreaks\nKnown reporting multiplier and dispersion; constant-SIR control',fontsize=12)
fig.savefig(p/'single_pass_posterior.png',dpi=150);plt.close(fig)
md='''# 编码器直接输出后验：独立测试结果

## 结论

本次编码器仅运行一次，即输出 β、α 的联合高斯近似后验（位于标准化对数坐标）。测试时没有 SIR 求解、网格查询、优化或权重更新。仅在输出后抽样计算参数均值和区间。

这是固定已知 ρ=0.10、k=10 的纯 SIR 对照。数值后验指导训练是新方法，不是原始 ELBO 训练，也不是完整神经残差 Hybrid 模型已经达到这些指标。

## 训练与数据隔离

- 训练：12,000 条曲线，种子 3101。只用曲线计算 SIR 网格后验的均值与协方差，不把生成时的真实参数当作训练标签。
- 验证：1,000 条曲线，种子 3102。依据后验分布的验证损失选择模型；没有根据测试结果选择。
- 测试：模型选择完成后才生成 500 条曲线，种子 3103。真实参数只用于最终评分；网格只用于评分后的参考检查。
- 每条曲线 120 天，N=100,000、I0=20。β、α 先验与已有两参数诊断相同。
- 输入同时包含 log(1+y) 和 sqrt(y)，保留 120 个时间位置；标准化统计量只从训练集计算。
- 编码器为 256→256→128 隐层的 MLP，输出两个均值和三个 Cholesky 系数，表达联合后验的宽度与相关性。
- 训练 160 轮，AdamW 与余弦学习率衰减；按验证分布损失选择第 159 轮。

## 目标函数

在训练曲线上，将数值后验的均值 μg、协方差 Σg 作为分布目标，最小化其矩匹配高斯到编码器高斯的 KL。对高斯编码器而言，梯度等价于数值后验到编码器的交叉熵梯度；数值后验自身可以不是高斯。

因此，这不是对真实参数点值的普通回归。训练目标也约束不确定性与参数相关性。记录的 moment KL 是矩匹配高斯间的 KL，不等于完整非高斯数值后验的真实 KL。

## 测试结果

| 参数 | 编码器相关系数 | 编码器 RMSE | 编码器偏差 | 编码器 90% 覆盖率 | 网格相关系数 | 网格 RMSE |
|---|---:|---:|---:|---:|---:|---:|
'''
for name in ['beta','alpha']:
 m=r['metrics'][name];g=r['reference'][name]
 md+=f"| {name} | {m['corr']:.3f} | {m['rmse']:.4f} | {m['bias']:+.4f} | {m['cover90']:.1%} | {g['corr']:.3f} | {g['rmse']:.4f} |\n"
md+='''
这些是新测试集的结果，不能与上一轮不同测试数据上的 0.906 直接比较。

## 后验分布是否完全准确？

不是。α 的平均后验标准差为 '''+f"{r['reference']['alpha']['mean_encoder_sd']:.4f}，数值参考为 {r['reference']['alpha']['mean_grid_sd']:.4f}。"+'''
均值和宽度较接近，但不能由平均指标推断每条曲线的后验都准确。

'''
md+=f"β、α 的边缘累积分布最大差异，在所有测试曲线上的平均值分别为 {r['marginal_cdf_max_error_mean'][0]:.3f} 和 {r['marginal_cdf_max_error_mean'][1]:.3f}；其第 90 百分位分别为 {r['marginal_cdf_max_error_p90'][0]:.3f} 和 {r['marginal_cdf_max_error_p90'][1]:.3f}。这说明一部分曲线仍有明显的后验形状误差。\n"
md+='''
覆盖率 92.8% 略高于目标 90%，不应表述为完美校准。当前仅一次训练和一个 500 条曲线测试集，需进一步独立重复验证。

## 数值参考检查

训练网格 301×301、范围 ±5；验证网格 401×401、范围 ±5。
最终测试比较 501×501、范围 ±5 和 751×751、范围 ±6 的参考。
'''
md+=f"最大标准化后验均值变化 {r['grid_check']['max_mu_change']:.4g}；最大协方差元素变化 {r['grid_check']['max_cov_change']:.4g}；细网格的最大边界后验质量 {r['grid_check']['max_boundary_mass']:.3g}。\n"
md+='''
## 可复现文件

- `encoder_posterior.py`：数值后验目标、训练与冻结测试评估。
- `tests/check_direct_encoder.py`：检查网格计算、损失函数，以及推断严格只调用一次编码器、不调用 SIR/网格、不改权重。
- `results_encoder/direct/encoder.pt`：按验证集选定的权重与配置。
- `results_encoder/direct/evaluation.json`：完整指标。
- `results_encoder/direct/test_predictions.npz`：测试预测与参考汇总。
- `results_encoder/direct/training_targets.pt`：训练/验证后验目标，不包含测试后验。

```bash
/opt/anaconda3/envs/epidemic/bin/python encoder_posterior.py train
/opt/anaconda3/envs/epidemic/bin/python encoder_posterior.py evaluate
/opt/anaconda3/envs/epidemic/bin/python summarize_encoder.py
```

后续若根据本次测试结果修改方法，本次测试集应转为开发数据，最终评价需要新的保留数据。
原 Colab 对齐模型和 Notebook 未被替换。本轮文件保存在本地，尚未推送 GitHub。

![Single-pass encoder](single_pass_posterior.png)
'''
(p/'REPORT.md').write_text(md)
print(p/'REPORT.md')

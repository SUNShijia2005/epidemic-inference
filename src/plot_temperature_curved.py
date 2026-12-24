"""Report the frozen curved-family experiment without selecting display cases."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    out=Path('results_temperature/curved/evaluation');r=json.loads((out/'evaluation.json').read_text());sel=r['selection']['selected']
    names={'original':'上一轮模型','gaussian':'高斯后验继续训练','curved':'弯曲后验继续训练'}
    d=np.load(out/'test_data.npz');old=np.load(out/'original.npz');new=np.load(out/f'{sel}.npz')
    gauss=np.load(out/'gaussian.npz');curved=np.load(out/'curved.npz')
    delta=((curved['beta_mean']-d['beta'])**2).mean(1)-((gauss['beta_mean']-d['beta'])**2).mean(1)
    ix=np.random.default_rng(62004).integers(0,len(delta),(2000,len(delta)))
    attribution={'curved_minus_gaussian_mse':float(delta.mean()),'paired_bootstrap95':np.quantile(delta[ix].mean(1),[.025,.975]).tolist()}
    (out/'curvature_comparison.json').write_text(json.dumps(attribution,indent=2))
    fig,axes=plt.subplots(2,3,figsize=(14,7),sharex=True);t=np.arange(120)
    for i,ax in enumerate(axes.flat):
        ax.plot(t,d['beta'][i],color='black',lw=2,label='True beta(t)')
        ax.plot(t,old['beta_mean'][i],color='#d77931',ls='--',label='Previous model mean')
        ax.plot(t,new['beta_mean'][i],color='#2471a3',label=f'Selected ({sel}) mean')
        ax.fill_between(t,new['beta_lo90'][i],new['beta_hi90'][i],color='#2471a3',alpha=.18,label='Selected 90% pointwise interval')
        ax.set(title=f'New test case {i+1}',xlabel='Day',ylabel='Transmission rate beta(t)');ax.grid(alpha=.15)
    handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False)
    fig.suptitle('Posterior-family experiment: first six new test cases\nObserved temperature and known response law; no parameter labels',fontsize=13)
    fig.tight_layout(rect=[0,.07,1,.92]);fig.savefig(out/'comparison.png',dpi=170);plt.close(fig)
    oldm=r['models']['original'];newm=r['models'][sel];reduction=1-newm['beta_path']['rmse']/oldm['beta_path']['rmse']
    lines=['# 第二轮改进：更灵活的后验','', '## 结论','',f'验证集选中：**{names[sel]}**。在相同的全新 2,000 条测试曲线上，β(t) RMSE 相对上一轮变化为降低 {reduction:.2%}；90% 区间实际覆盖率为 {newm["beta_path"]["cover90"]:.2%}。不能仅根据验证损失下降就宣称参数恢复明显改善，具体见配对评价。','',
    '## 本轮改变','',
    '保持温度公式、SIR 生成器和解码器、先验、噪声以及输入数据类型不变。从上一轮 fresh 权重开始，同时训练高斯后验对照和弯曲后验候选，各 100 轮，每轮 8,000 条新病例。两者训练数据和优化设置相同。候选增加三个系数，让参数后验中的关系可以弯曲；零系数时严格等于原高斯后验。','',
    '新变换的雅可比行列式为 1，因此可以保持精确的熵计算，并用高斯四阶矩计算普通 ELBO 的 KL 项。独立数值密度检查验证了公式；没有用参数真值或其他后验教模型。','',
    '验证集只使用病例与温度。选择及权重哈希保存后，才生成新测试（种子62003）。没有用先前测试集调参，也没有测试时优化或手工放大区间。所有结果都是观测温度、已知温度关系的合成设置；没有加入原 Hybrid 的自由神经残差。','',
    '## 同一批新测试结果','',
    '本轮测试集与上一轮不同，不能把这里的绝对 RMSE 和上一份报告直接比较。这一批有少数误差很大的曲线，均保留在评价里。','',
    '| 方案 | 验证损失↓ | β(t) RMSE↓ | β(t) 90%覆盖率 | α相关性 | κ相关性 |','|---|---:|---:|---:|---:|---:|']
    for n,v in r['models'].items():lines.append(f'| {names[n]} | {r["selection"]["validation_scores"][n]["mean"]:.5f} | {v["beta_path"]["rmse"]:.5f} | {v["beta_path"]["cover90"]:.2%} | {v["parameters"]["alpha"]["corr"]:.4f} | {v["parameters"]["kappa"]["corr"]:.4f} |')
    mse_old=((old['beta_mean']-d['beta'])**2).mean(1);mse_new=((new['beta_mean']-d['beta'])**2).mean(1)
    tail={'previous_top5_squared_error_share':float(np.sort(mse_old)[-5:].sum()/mse_old.sum()),'selected_top5_squared_error_share':float(np.sort(mse_new)[-5:].sum()/mse_new.sum()),'previous_median_curve_rmse':float(np.median(np.sqrt(mse_old))),'selected_median_curve_rmse':float(np.median(np.sqrt(mse_new)))}
    (out/'tail_diagnostics.json').write_text(json.dumps(tail,indent=2))
    lines+=['',f'区间平均宽度由 {oldm["average_band_width"]:.5f} 增至 {newm["average_band_width"]:.5f}；变宽来自 ELBO 学到的后验，没有事后按答案放大。',f'本批最差五条曲线贡献了上一轮模型总平方误差的 {tail["previous_top5_squared_error_share"]:.1%}。每条曲线 RMSE 的中位数从 {tail["previous_median_curve_rmse"]:.5f} 变为 {tail["selected_median_curve_rmse"]:.5f}。这些是评价后的描述性检查，不用于删数据或选模型。','','## 配对误差比较','', '下列差值均为候选减去上一轮，负的均方误差差值表示改善；按整条曲线配对自助抽样，不能把相邻日期当作独立样本。','']
    for n,v in r['paired_vs_original'].items():lines.append(f'- {names[n]}：均方误差差值 {v["mse_difference"]:.7f}，95% 区间 {v["mse_difference_bootstrap95"]}；{v["fraction_curves_lower_rmse"]:.2%} 的曲线误差更低。')
    lines+=['',f'弯曲后验减去同预算高斯对照的均方误差差值：{attribution["curved_minus_gaussian_mse"]:.7f}，配对 95% 区间：{attribution["paired_bootstrap95"]}。若区间包含0，不能把改善明确归因于后验弯曲。','','## 数值和解释限制','',
    '弯曲后验用固定的 4,096 个 Sobol 正态样本计算均值与区间，编码器只运行一次。测试前在前 16 条验证病例上与 16,384 个样本比较，具体差异见 integration_check.json。高斯模型仍用解析均值和区间。后验抽样不是用真实参数拟合答案。','',
    '区间是逐日边缘区间，不是同时覆盖整条曲线的保证。只有一个继续训练随机种子，测试自助抽样不包含训练波动。若覆盖率明显低于90%，仍不能称为准确后验。旧权重与旧报告均保留。','',
    '## 对照图','', '黑线是真实值、橙色虚线是上一轮模型、蓝线为验证选中的模型。始终展示新测试集前六条，不按效果挑选。','', '![新旧估计对照](comparison.png)','',
    '复现入口：`python run.py train-temperature-curved --mode gaussian` 与 `--mode curved`，然后 `python run.py evaluate-temperature-curved`、`python run.py plot-temperature-curved`。已有冻结评价时评估脚本会停止，避免覆盖。预测：`python run.py predict-temperature-curved observations.npz`；输入仅含 y 和 temperature。','']
    (out/'REPORT.md').write_text('\n'.join(lines))
if __name__=='__main__':main()

"""Plot all prespecified display cases and summarize the frozen new test."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    out=Path('results_temperature/improvement/evaluation')
    r=json.loads((out/'evaluation.json').read_text());selected=r['selection']['selected']
    d=np.load(out/'test_data.npz');old=np.load(out/'original.npz');new=np.load(out/f'{selected}.npz')
    fig,axes=plt.subplots(2,3,figsize=(14,7),sharex=True)
    t=np.arange(120)
    for i,ax in enumerate(axes.flat):
        ax.plot(t,d['beta'][i],color='black',label='True beta(t)',lw=2)
        ax.plot(t,old['beta_mean'][i],color='#d77931',ls='--',label='Original mean',lw=1.8)
        ax.plot(t,new['beta_mean'][i],color='#2471a3',label=f'{selected.capitalize()} mean',lw=1.8)
        ax.fill_between(t,new['beta_lo90'][i],new['beta_hi90'][i],color='#2471a3',alpha=.18,label='Selected 90% pointwise interval')
        ax.set(title=f'New test case {i+1}',xlabel='Day',ylabel='Transmission rate beta(t)');ax.grid(alpha=.15)
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False)
    fig.suptitle('Same new test cases: original versus validation-selected continuation\nObserved temperature; known response law; no parameter labels',fontsize=13)
    fig.tight_layout(rect=[0,.07,1,.92]);fig.savefig(out/'comparison.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for j,(ax,name) in enumerate(zip(axes,['beta0','alpha','kappa'])):
        truth=d['theta'][:,j];pred=new['parameter_mean'][:,j]
        ax.scatter(truth,pred,s=5,alpha=.25)
        lo=min(truth.min(),pred.min());hi=max(truth.max(),pred.max());ax.plot([lo,hi],[lo,hi],'k--')
        ax.set(xlabel='True parameter',ylabel='Posterior mean',title=f'{name}: r={r["models"][selected]["parameters"][name]["corr"]:.3f}');ax.grid(alpha=.15)
    fig.tight_layout();fig.savefig(out/'parameters.png',dpi=170);plt.close(fig)
    lines=['# 温度 β(t)：正确性约束下的改进实验','',
        '## 本轮结论','',
        '每轮新模拟病例的方案被验证集选中。在同一批新测试曲线上，β(t) RMSE 从 0.04541 降为 0.04413（约降低 2.8%），α 相关性从 0.7745 升为 0.7852。90% 区间覆盖率从 79.48% 升至 80.46%，仍明显偏低。结论是小幅改善，没有彻底解决，也没有保证每条曲线更好。','',
        '## 做了什么','',
        '保持温度公式、SIR、先验、噪声、编码器结构和普通 ELBO 不变。比较原模型、继续学习原来 8,000 条病例、每轮学习新生成的 8,000 条病例三个方案。后两者都从原模型开始，用相同优化设置继续 100 轮。新病例的真实参数仅用于模拟，进入训练函数的只有病例和温度。','',
        '没有真实参数监督、后验教师、测试时优化、手工放大区间，也没有用测试结果选模型。','',
        '## 验证集选择','',
        f'仅按病例与温度的验证 ELBO 选择：**{selected}**。ELBO 负值损失越低越好。选择及权重哈希写入 selection.json 后，才生成全新 2,000 条测试曲线（种子 54003）。这不是原来的六张图所在测试集。','',
        '| 方案 | 验证损失 |','|---|---:|']
    names={'original':'原模型','fixed':'继续原数据','fresh':'每轮新数据'}
    for n,v in r['selection']['validation_scores'].items():lines.append(f'| {names[n]} | {v["mean"]:.5f} |')
    lines+=['','## 同一批新测试数据上的结果','','| 方案 | β(t) RMSE↓ | β(t) 90%区间覆盖率 | α相关性 | κ相关性 | 温度影响方向正确率 |','|---|---:|---:|---:|---:|---:|']
    for n,v in r['models'].items():lines.append(f'| {names[n]} | {v["beta_path"]["rmse"]:.5f} | {v["beta_path"]["cover90"]:.2%} | {v["parameters"]["alpha"]["corr"]:.4f} | {v["parameters"]["kappa"]["corr"]:.4f} | {v["kappa_sign_accuracy"]:.2%} |')
    if selected!='original':
        v=r['paired_vs_original'][selected];oldm=r['models']['original'];newm=r['models'][selected]
        lines+=['','## 改进有多确定','',f'选中模型减去原模型的 β(t) 均方误差差值：{v["mse_difference"]:.7f}；按整条曲线配对自助抽样的 95% 区间：{v["mse_difference_bootstrap95"]}。负值表示误差降低。',f'逐条曲线有 {v["fraction_curves_lower_rmse"]:.2%} 的 RMSE 更小，不能说每条都改善。',f'β(t) 区间平均宽度：原模型 {oldm["average_band_width"]:.5f}，选中模型 {newm["average_band_width"]:.5f}。区间由学到的后验直接生成，没有按真值调宽。']
    lines+=['','## 解释限制','',
        '模型仍然看到温度，温度影响公式已知；这不是只凭病例估计任意 β(t)。解码器仍是温度公式加 SIR，没有原 Hybrid 的自由神经残差。','',
        '三维高斯后验是一种近似。若覆盖率仍低于 90%，就不能称为准确后验。模型可能在病例信息不足时仍有偏差。本轮仅一个继续训练随机种子，自助抽样不包含重新训练的波动。','',
        '新测试只在选定方案后评价一次；原模型、原报告和默认预测入口未覆盖。继续训练的数据由同一模拟机制生成，结论仅适用于这个合成分布，未验证现实疾病。','',
        '## 图','',
        '![前六条新测试曲线：黑线真值，橙线原估计，蓝线新估计](comparison.png)','',
        '![参数估计](parameters.png)','',
        '复现：在项目目录依次运行 `python src/improve_temperature_beta.py --mode fixed`、`python src/improve_temperature_beta.py --mode fresh`、`python src/evaluate_temperature_improvement.py`、`python src/plot_temperature_improvement.py`。已有评估记录时，评估脚本主动停止以保护已冻结选择。预测可用 `python run.py predict-temperature --help` 查看自定义 checkpoint 参数。','']
    (out/'REPORT.md').write_text('\n'.join(lines))
if __name__=='__main__':main()

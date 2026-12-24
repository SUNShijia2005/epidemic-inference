"""Readable plots and Chinese report from saved temperature experiment results."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import temperature_beta_vae as T

ROOT=Path(__file__).resolve().parents[1]/'results_temperature'


def generation_example():
    """Same first two training curves; presentation-only changes."""
    from matplotlib.ticker import MaxNLocator
    d=T.simulate(8000,41001)
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':13,
                         'axes.labelsize':13,'xtick.labelsize':12,'ytick.labelsize':12,
                         'axes.spines.top':False,'axes.spines.right':False}):
        fig,axes=plt.subplots(3,2,figsize=(15,12),sharex=True)
        fig.subplots_adjust(left=.085,right=.975,bottom=.16,top=.79,hspace=.48,wspace=.25)
        fig.suptitle('How the synthetic case data are generated',fontsize=25,fontweight='bold',y=.975)
        fig.text(.5,.932,'1. Specify temperature   →   2. Compute true β(t)   →   3. Simulate reported cases',
                 ha='center',fontsize=16,color='#334155')
        fig.text(.5,.895,r'$\beta(t)=\beta_0\,\exp\!\left[\kappa\,\frac{T(t)-T(0)}{10}\right]$',
                 ha='center',fontsize=20)
        day=np.arange(120)
        for j in range(2):
            theta=d['theta'][j].numpy()
            x=(axes[0,j].get_position().x0+axes[0,j].get_position().x1)/2
            relation='Higher temperature → lower β' if theta[2]<0 else 'Higher temperature → higher β'
            fig.text(x,.852,f'Example {j+1}  |  κ = {theta[2]:+.3f}',ha='center',fontsize=18,fontweight='bold')
            fig.text(x,.823,relation,ha='center',fontsize=13,color='#475569')
            axes[0,j].plot(day,d['temperature'][j],color='#c47217',lw=3)
            axes[0,j].set(title='1  |  Assumed temperature',ylabel='Temperature (°C)')
            axes[1,j].plot(day,d['beta'][j],color='#7c3c94',lw=3)
            axes[1,j].set(title='2  |  True transmission rate',ylabel='β(t) (per day)')
            axes[2,j].plot(day,d['mean'][j],color='#172b4d',lw=2.5,zorder=2,label='Expected reported cases')
            axes[2,j].scatter(day,d['y'][j],s=23,color='#00859b',alpha=.85,zorder=3,
                              edgecolors='white',linewidths=.35,label='Simulated observations')
            axes[2,j].set(title='3  |  SIR + reporting + observation noise',xlabel='Time (days)',ylabel='Reported cases per day')
            axes[2,j].set_ylim(bottom=-.10 if j==0 else -9)
            axes[2,j].yaxis.set_major_locator(MaxNLocator(integer=True,nbins=5))
            for ax in axes[:,j]:
                ax.set_xlim(0,120);ax.set_xticks(np.arange(0,121,20))
                ax.grid(axis='both',alpha=.16);ax.set_axisbelow(True)
                title=ax.get_title();ax.set_title('')
                ax.set_title(title,loc='left',fontsize=14,pad=10,fontweight='bold')
        handles,labels=axes[2,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.085),
                   ncol=2,frameon=False,fontsize=14,markerscale=1.4)
        fig.text(.5,.06,'Two independent simulations (first two training examples); each column uses its own vertical scales.',
                 ha='center',fontsize=12,color='#475569')
        fig.text(.5,.036,'These are generating values, not fitted results. Temperature effects are synthetic assumptions.',
                 ha='center',fontsize=12,color='#475569')
        fig.savefig(ROOT/'generation_example.png',dpi=300,facecolor='white')
        fig.savefig(ROOT/'generation_example.svg',facecolor='white')
        plt.close(fig)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--generation-only',action='store_true');a=ap.parse_args()
    import torch
    torch.set_num_threads(1)
    generation_example()
    if a.generation_only:return
    out=ROOT/'evaluation';result=json.loads((out/'evaluation.json').read_text())
    selected=str(result['selection']['selected_seed'])
    data=np.load(out/'test_data.npz');pred=np.load(out/f'predictions_seed{selected}.npz')
    fig,axes=plt.subplots(2,3,figsize=(14,7),layout='constrained',sharex=True)
    for i,ax in enumerate(axes.flat):
        ax.fill_between(np.arange(120),pred['beta_lo90'][i],pred['beta_hi90'][i],color='#4aa2b5',alpha=.25,label='90% pointwise interval')
        ax.plot(data['beta'][i],color='#222222',lw=1.6,label='True beta(t)')
        ax.plot(pred['beta_mean'][i],color='#087c96',lw=1.6,label='Estimated mean')
        ax.set(title=f"Test curve {i} | true kappa {data['theta'][i,2]:+.2f}",xlabel='Day',ylabel='beta(t) per day')
        ax.grid(alpha=.15)
        if i==0:ax.legend(fontsize=8)
    fig.suptitle('Recovering beta(t) from observed cases AND temperature\nFirst six untouched test curves, fixed indices | shared temperature law in generator and decoder',fontsize=12)
    fig.savefig(out/'beta_time_recovery.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4.4),layout='constrained')
    for j,(name,label) in enumerate([('beta0',r'$\beta_0$'),('alpha',r'$\alpha$'),('kappa',r'$\kappa$')]):
        truth=data['theta'][:,j];mean=pred['parameter_mean'][:,j];lo=min(truth.min(),mean.min());hi=max(truth.max(),mean.max())
        axes[j].scatter(truth,mean,s=7,alpha=.35,color='#167d9a',edgecolors='none')
        axes[j].plot([lo,hi],[lo,hi],'k--',lw=1)
        s=result['models'][selected]['parameters'][name]
        axes[j].set(title=f"{label}: correlation {s['corr']:.3f}\nRMSE {s['rmse']:.4f} | coverage {s['cover90']:.1%}",xlabel='Generating value',ylabel='Posterior mean')
        axes[j].set_aspect('equal',adjustable='box')
    fig.suptitle('Global parameters inferred from cases and observed temperature',fontsize=12)
    fig.savefig(out/'parameter_recovery.png',dpi=180);plt.close(fig)
    reconstruction=np.load(out/'example_reconstruction.npz')
    fig,axes=plt.subplots(2,3,figsize=(14,7),layout='constrained')
    for i,ax in enumerate(axes.flat):
        ax.fill_between(np.arange(120),reconstruction['lo90'][i],reconstruction['hi90'][i],color='#4aa2b5',alpha=.25,label='90% predictive interval')
        ax.plot(data['y'][i],'.',ms=3,color='#333333',label='Observed cases')
        ax.plot(reconstruction['mean'][i],color='#087c96',label='Posterior expected cases')
        ax.set(title=f'Test curve {i}',xlabel='Day',ylabel='Reported cases')
        if i==0:ax.legend(fontsize=8)
    fig.suptitle('Case reconstruction is an in-sample posterior predictive check, not a future forecast',fontsize=12)
    fig.savefig(out/'case_reconstruction.png',dpi=180);plt.close(fig)
    row=result['models'][selected];b=row['beta_path']
    text=['# 温度驱动 β(t) 恢复实验','',
          '## 本轮结论','',
          '在温度可观测、响应公式已知的合成设置下，模型恢复了部分传播率变化信号，轨迹误差小于把真实 β(t) 压成常数的诊断对照。但标称 90% 的逐日区间仅覆盖约 77.5%，存在明显欠覆盖，不能说后验已准确。α 的恢复也比此前不同任务中的结果弱。',
          '两个训练种子的结果相近；验证均值差异非常小，不应把选中种子解释成稳定优于另一个种子。',
          '',
          '## 实验回答的问题','',
          '给定病例曲线和已观测温度，在生成与拟合使用同一温度关系时，模型能否恢复随时间变化的 β(t)？',
          '这不是“仅凭病例恢复任意 β(t)”的实验。温度函数形式预先指定，不是让网络发现未知温度机制。',
          '', '## 采用的模型','',
          'β(t) = β0 × exp[κ × (T(t) − T(0)) / 10]。模型同时估计 β0、α 和温度效应 κ；ρ=0.10、k=10 为已知值。',
          '温度上升时，κ>0 对应传播率上升，κ<0 对应下降。这只是合成设定，不是现实疾病的温度规律。',
          '神经网络编码器输出三维相关高斯后验，温度公式与 SIR 构成可微解码器；本对照没有原 Hybrid 的自由神经残差，也不是逐日潜变量 z_t 模型。',
          '', '## 数据与训练隔离','',
          '- 8,000 条训练曲线，800 条验证曲线；使用两个训练随机种子，各训练 200 轮。',
          '- 训练只使用病例与温度，通过普通 ELBO 学习，没有参数标签或后验教师。',
          f"- 验证集选择训练种子 {selected} 的模型；记录选择后才生成 1,000 条新测试曲线，种子 41003。",
          '- 测试一次编码器推断，通过解析变换获得 β(t) 的均值和逐日 90% 边缘区间，不做测试时优化。',
          '', '## β(t) 的新测试结果','',
          f"- 所有测试日点的 RMSE：{b['rmse']:.5f}；合并相关性：{b['corr']:.4f}。",
          f"- 按整条曲线自助抽样的 RMSE 95% 区间：[{b['rmse_bootstrap95'][0]:.5f}, {b['rmse_bootstrap95'][1]:.5f}]。",
          f"- 逐日 90% 区间实际覆盖率：{b['cover90']:.2%}。",
          f"- 每条曲线相对 RMSE 的中位数：{b['median_relative_curve_rmse']:.2%}（曲线 RMSE 除以真实平均 β）。",
          f"- 每条曲线 RMSE 的中位数及第 90 百分位：{b['per_curve_rmse_quantiles'][1]:.5f}、{b['per_curve_rmse_quantiles'][2]:.5f}。",
          f"- 相对第一天的 log β 变化量 RMSE：{b['log_relative_change_rmse']:.5f}。",
          f"- 当日观测病例至少为 5 的日点 RMSE：{b['days_with_at_least_5_cases']['rmse']:.5f}。",
          f"- 温度影响方向判断正确率：{row['kappa_sign_accuracy_all']:.2%}；真实 |κ|≥0.15 的 {row['count_abs_true_kappa_at_least_015']} 条曲线中为 {row['kappa_sign_accuracy_abs_true_at_least_015']:.2%}。",
          '', '合并相关性会同时反映不同曲线的基准水平和时间变化，不能单独作为“时变恢复成功”的证据；需结合 κ、变化量误差和轨迹图。',
          f"真实 β(t) 的最佳常数近似，其整体 RMSE 为 {result['oracle_constant_beta_rmse']:.5f}。这个常数通过真值计算，仅用于评价，不是模型收到的答案或可部署的预测。",
          f"模型与最佳常数近似的 MSE 差异，按曲线自助抽样的 95% 区间为 [{b['mse_minus_oracle_constant_bootstrap95'][0]:.6f}, {b['mse_minus_oracle_constant_bootstrap95'][1]:.6f}]；小于零表示时变预测误差更小。这是测试样本的不确定性，不包含重新训练的全部波动。",
          '', '## 三个未知量的恢复','', '| 参数 | 相关性 | RMSE | 偏差 | 90% 覆盖率 |', '|---|---:|---:|---:|---:|']
    for name,s in row['parameters'].items():text.append(f"| {name} | {s['corr']:.4f} | {s['rmse']:.5f} | {s['bias']:+.5f} | {s['cover90']:.2%} |")
    text+=['','## 两个训练随机种子的结果','', '| 训练种子 | β(t) RMSE | β(t) 覆盖率 | α 相关性 | κ 相关性 |','|---|---:|---:|---:|---:|']
    for name,s in result['models'].items():text.append(f"| {name} | {s['beta_path']['rmse']:.5f} | {s['beta_path']['cover90']:.2%} | {s['parameters']['alpha']['corr']:.4f} | {s['parameters']['kappa']['corr']:.4f} |")
    text+=['','## 图与解释边界','',
           '- [温度如何生成病例](../generation_example.png)：原训练集前两条，展示温度、真实 β(t) 和病例。',
           '- [β(t) 轨迹恢复](beta_time_recovery.png)：测试集前六条，不按效果挑选。',
           '- [参数真值与估计散点图](parameter_recovery.png)：β0、α、κ。',
           '- [病例重建](case_reconstruction.png)：同一观测窗口的后验预测检查，不是未来预测。',
           '- 轨迹图的阴影是逐日边缘可信区间，不保证整条曲线以 90% 概率同时落入；各时间点相关。',
           '- 温度在整个窗口可观测，关系形式已知；没有验证真实数据、未知温度机制或只有病例的情形。',
           '- 没有把原有两参数结果当成本次实验成绩，原默认权重未替换。',
           '', '具体代码与预先设定见 [实验记录](../PROTOCOL.md)，原始指标见 evaluation.json。']
    (out/'REPORT.md').write_text('\n'.join(text)+'\n')


if __name__=='__main__':main()

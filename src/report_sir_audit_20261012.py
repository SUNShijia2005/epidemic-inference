"""Present completed diagnostic evidence without changing any model."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path('results_brownian/audit_20261012')

def main():
    simple=json.loads((OUT/'simple_sir.json').read_text());decoder=json.loads((OUT/'decoder_audit.json').read_text());local=json.loads((OUT/'joint_inference_diagnostic.json').read_text());integ=json.loads((OUT/'integration.json').read_text())
    data=np.load(OUT/'simple_sir_data.npz');numerical=np.load(OUT/'integration_curves.npz')
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})
    fig,ax=plt.subplots(1,3,figsize=(15,4.8));fig.subplots_adjust(top=.76,bottom=.2,wspace=.3)
    truth=data['truth'][:,1];mean=data['vae_mean'][:,1];ref=data['reference_mean']
    ax[0].scatter(truth,mean,s=10,alpha=.3,color='#168b97');lim=[min(truth.min(),mean.min())*.95,max(truth.max(),mean.max())*1.02]
    ax[0].plot(lim,lim,'--',color='#243b53');ax[0].set(xlabel='True recovery rate alpha',ylabel='VAE posterior mean',title='Constant-SIR parameter recovery')
    ax[1].scatter(ref,mean,s=10,alpha=.35,color='#168b97');ax[1].plot(lim,lim,'--',color='#243b53');ax[1].set(xlabel='Numerical posterior mean',ylabel='VAE posterior mean',title='Compare with same-model reference')
    i=np.arange(512);width=(data['vae_hi'][:,1]-data['vae_lo'][:,1])/(data['reference_hi']-data['reference_lo'])
    ax[2].hist(width,bins=30,color='#168b97',alpha=.7);ax[2].axvline(1,ls='--',color='#243b53');ax[2].set(xlabel='VAE interval width / reference width',ylabel='Epidemics',title='Interval widths are close')
    fig.suptitle('Frozen VAE audit on 512 new constant-SIR epidemics',fontsize=18,weight='bold',y=.96)
    fig.text(.5,.86,f"Alpha: VAE coverage {simple['vae']['coverage90']:.2%}, RMSE {simple['vae']['rmse']:.4f}; numerical reference coverage {simple['numerical_posterior']['coverage90']:.2%}, RMSE {simple['numerical_posterior']['rmse']:.4f}",ha='center',fontsize=11)
    fig.text(.5,.055,'Constant beta and alpha; known reporting/noise settings. Reference used only for evaluation, never as a training target.',ha='center',fontsize=10)
    for a in ax:a.grid(alpha=.15)
    fig.savefig(OUT/'simple_sir_audit.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(12,4.8));fig.subplots_adjust(top=.78,bottom=.2,wspace=.25)
    for key,label,style in [('reference','High-accuracy ODE','-'),('euler2','Current: 2 Euler steps/day','--'),('euler16','16 Euler steps/day',':')]:ax[0].plot(numerical[key][0],ls=style,label=label)
    ax[0].set(xlabel='Day',ylabel='Expected reported cases',title='First preselected prior trajectory');ax[0].legend(fontsize=9)
    steps=np.array([2,4,8,16,32,64]);err=np.array([integ['euler_substeps'][str(s)]['mean_relative_L1'] for s in steps])*100
    ax[1].plot(steps,err,'o-',color='#168b97');ax[1].set(xlabel='Euler steps per day',ylabel='Mean relative curve L1 error (%)',title='Numerical error across 16 fixed trajectories',xscale='log');ax[1].set_xticks(steps,steps)
    fig.suptitle('SIR numerical integration accuracy needs attention',fontsize=18,weight='bold',y=.96)
    fig.text(.5,.07,'Same parameters and daily beta paths; DOP853 reference. This is not a parameter-estimation error or a coverage correction.',ha='center',fontsize=10)
    for a in ax:a.grid(alpha=.15)
    fig.savefig(OUT/'integration_audit.png',dpi=170);plt.close(fig)
    (OUT/'REPORT.md').write_text(f'''# 2026-10-12：VAE / SIR 代码与误差来源排查

## 结论

1. **简单的固定参数SIR并非完全估不准。** 在512条新模拟疫情（519001）上，冻结的纯SIR VAE恢复率相关性{simple['vae']['correlation']:.3f}、RMSE {simple['vae']['rmse']:.5f}、90%覆盖率{simple['vae']['coverage90']:.2%}；同一模型的数值后验参考RMSE {simple['numerical_posterior']['rmse']:.5f}、覆盖率{simple['numerical_posterior']['coverage90']:.2%}。本批样本的两种覆盖率恰好相同，不代表后验完全一样；其抽样区间包含90%。
2. **简单SIR的剩余误差更像中心误差，不能一概说区间太窄。** VAE/参考区间宽度比中位数{simple['median_vae_to_reference_interval_width']:.3f}；后验均值偏差按参考标准差归一化后的RMS为{simple['posterior_mean_error_in_reference_sd_rms']:.3f}。即使数值后验也有非零参数恢复误差，噪声病例不保证精确恢复每次生成值。
3. **当前时间变化VAE仍有编码器优化余量。** 在另外16条新病例上，固定协方差和曲率、仅用病例ELBO调整后验中心，16/16条ELBO都改善且超过两倍配对MC标准误；平均改善{local['arms']['mean_only']['mean_elbo_improvement']:.3f} nats。再允许Gaussian基础尺度调整，平均改善{local['arms']['mean_and_scales']['mean_elbo_improvement']:.3f} nats。这只证明存在局部优化余量，不能宣称已确定全部欠覆盖原因、找到精确后验或提高了覆盖率。没有在这16条上按真值挑选改进。
4. **SIR数值积分需要改进。** 在16条预先固定的先验轨迹上，每天2步Euler相对高精度连续SIR的预期病例曲线L1相对误差平均{integ['euler_substeps']['2']['mean_relative_L1']:.2%}、最大{integ['euler_substeps']['2']['max_relative_L1']:.2%}。16步时平均{integ['euler_substeps']['16']['mean_relative_L1']:.2%}，64步时{integ['euler_substeps']['64']['mean_relative_L1']:.2%}。这是病例曲线离散化误差，不是参数误差，也不是覆盖率差。旧实验生成与拟合使用同一2步离散模型，因此不能把此前欠覆盖直接归因于这个误差。

## Bug检查及实际修复

- 独立NumPy SIR与当前PyTorch解码器逐项一致（本次最大均值差{decoder['independent_numpy_vs_torch_max_mean_abs_error']:.3g}）。
- 独立负二项PMF与C++似然最大绝对差{decoder['independent_NB_vs_compiled_max_loglik_abs_error']:.3g}；初始beta、多个beta增量和alpha梯度的有限差分检查最大缩放误差{decoder['finite_difference_max_scaled_gradient_error']:.3g}。
- 联合后验KL、单位Jacobian、非零曲率下的梯度、矩与区间、一次编码器调用检查通过。检查通过仅限覆盖的样本/路径，不是保证所有代码无bug。
- **修复了C++似然接口缺少形状/批大小/有限值检查的问题。** 之前若传错数组，底层无法知道边界；现在在进入C++前明确拒绝非法输入。合法训练和推断输入的计算未改变，因此这不是现有欠覆盖的解释。
- 本轮没有修改生产权重、默认预测模型、先验或区间分位数。也没有静默换积分器；直接换积分器会改变似然，需要独立验证和重新训练。

## 数值参考可信度与边界

固定SIR数值参考：标准化潜变量范围±6，501×501网格；前32条用751×751复核。最大边界质量{simple['numerical_checks']['max_boundary_mass']:.3g}，后验均值最大变化{simple['numerical_checks']['max_mean_difference_501_751']:.3g}，区间端点最大变化{simple['numerical_checks']['max_interval_endpoint_difference_501_751']:.3g}。参考仍有网格离散化误差，覆盖率只能按本次分辨率解释。

固定SIR只有常数beta和alpha未知，不能冒充整个Brownian beta(t)模型的参考。原Brownian结果约80%/83%的覆盖率与本次简单SIR结果属于不同任务，不能直接做模型优劣的同任务比较。

局部ELBO调整仅用于诊断，不是部署方法、不是新的VAE成绩，也不作为教师训练编码器。`joint_diagnostic_counts.npy`是优化的唯一观测输入，没有读取参数真值。模型哈希确认未变。

## 下一步优先顺序

先为高精度SIR求解器建立独立验证，再以单因素对照检验积分精度对训练和恢复的影响；同时保留原模型作对照。之后针对已观察到的编码器中心误差改进学习，而不是仅依据真值分组手动调宽区间。Brownian模型是否还存在主要的后验形状误差，需要同模型参考进一步区分，当前证据不足以断言原因唯一。

所有真值和数值参考仅用于审计评分；未进入训练或校准。本批新病例从此是诊断数据，后续模型最终评价必须换新的独立测试集。

[简单SIR图](simple_sir_audit.png) · [积分精度图](integration_audit.png)
''')
    print('Report and two diagnostic figures saved.')

if __name__=='__main__':main()

"""Frozen-checkpoint repeated-seed evaluation; no fitting or calibration."""
import hashlib,json,time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import brownian_joint_curved as J
import brownian_joint_coupled as C
from evaluate_brownian_joint_upgrade import metrics
OUT=Path('results_brownian/joint_alpha_repeat')

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def grouping(y,cutpoints):
    total=y.sum(1).numpy();peak=y.argmax(1).numpy()
    groups={'case_total':{name:mask for name,mask in zip(['low','middle','high'],[total<=cutpoints[0],(total>cutpoints[0])&(total<=cutpoints[1]),total>cutpoints[1]])},
            'peak_day':{f'{start+1}-{end}':(peak>=start)&(peak<end) for start,end in [(0,40),(40,80),(80,120)]}}
    return groups


def diagnostic(data,p,groups):
    a=data['alpha'].numpy();b=data['beta'].numpy()
    ac=((a>=p['alpha_lo90'].numpy())&(a<=p['alpha_hi90'].numpy()))
    bc=((b>=p['beta_lo90'].numpy())&(b<=p['beta_hi90'].numpy()))
    out={}
    for category,masks in groups.items():
        out[category]={}
        for label,mask in masks.items():
            n=int(mask.sum())
            out[category][label]={'n':n,'alpha_coverage90':float(ac[mask].mean()) if n else None,
                'beta_coverage90':float(bc[mask].mean()) if n else None,
                'alpha_rmse':float(np.sqrt(np.mean((a[mask]-p['alpha_mean'].numpy()[mask])**2))) if n else None,
                'beta_rmse':float(np.sqrt(np.mean((b[mask]-p['beta_mean'].numpy()[mask])**2))) if n else None}
    out['miss_direction']={'alpha_true_below_interval':float((a<p['alpha_lo90'].numpy()).mean()),'alpha_true_above_interval':float((a>p['alpha_hi90'].numpy()).mean()),'beta_true_below_interval':float((b<p['beta_lo90'].numpy()).mean()),'beta_true_above_interval':float((b>p['beta_hi90'].numpy()).mean())}
    return out


def main():
    torch.set_num_threads(1)
    if (OUT/'evaluation_lock.json').exists():raise FileExistsError('Evaluation already locked/run')
    protocol=json.loads((OUT/'protocol.json').read_text())
    assert digest(Path(protocol['warm_start']))==protocol['warm_start_sha256']
    arms={'previous':(C,Path(protocol['warm_start'])),
          'current':(J,Path('results_brownian/joint_alpha_curved/model.pt'))}
    arms.update({f'seed{s}':(J,OUT/f'seed{s}'/'model.pt') for s in protocol['seeds']})
    locks={}
    for name,(backend,path) in arms.items():
        if name.startswith('seed'):
            sel=json.loads((path.parent/'selection.json').read_text())
            assert not sel['test_generated']
            assert digest(path)==sel['checkpoint_sha256']
            ck=torch.load(path,weights_only=False)
            assert ck['protocol']['epochs']==160 and ck['protocol']['warm_start_sha256']==protocol['warm_start_sha256']
            locks[name]={'path':str(path),'sha256':digest(path),'selected_epoch':sel['epoch'],'validation_negative_elbo':sel['validation']}
        else:locks[name]={'path':str(path),'sha256':digest(path)}
    # Group thresholds are defined from validation counts, before generating the test.
    yv=J.simulate(512,protocol['validation_seed'])['y']
    cutpoints=np.quantile(yv.sum(1).numpy(),[1/3,2/3]).tolist()
    lock={'checkpoints':locks,'test_generated':False,'test_seed':protocol['test_seed'],
          'validation_case_total_tertiles':cutpoints,'selection':'all three repeats included, no test-based choice'}
    (OUT/'evaluation_lock.json').write_text(json.dumps(lock,indent=2))
    print('All checkpoints frozen; generating new test once.',flush=True)
    data=J.simulate(protocol['test_size'],protocol['test_seed'])
    masks=grouping(data['y'],cutpoints)
    a=data['alpha'].numpy()
    masks['true_alpha_evaluation_only']={'<0.16':a<.16,'0.16-0.20':(a>=.16)&(a<.20),'0.20-0.24':(a>=.20)&(a<.24),'>=0.24':a>=.24}
    rng=np.random.default_rng(340002);boot=rng.integers(0,len(a),(1000,len(a)))
    all_metrics={};diagnostics={};preds={}
    for name,(backend,path) in arms.items():
        assert digest(path)==locks[name]['sha256']
        ck=torch.load(path,weights_only=False);m=backend.Model();m.load_state_dict(ck['model']);m.eval()
        start=time.perf_counter();p=backend.predict(m,data['y']);preds[name]=p
        assert all(torch.isfinite(v).all() for v in p.values())
        for param in ['alpha','beta']:assert (p[param+'_lo90']<p[param+'_hi90']).all()
        all_metrics[name]=metrics(data,p,boot);all_metrics[name]['prediction_seconds']=time.perf_counter()-start
        diagnostics[name]=diagnostic(data,p,masks)
        np.savez_compressed(OUT/(name+'_predictions.npz'),**{k:v.numpy() for k,v in p.items()})
        print(name,all_metrics[name],flush=True)
    # Each paired difference uses the same epidemic and whole-epidemic bootstrap.
    paired={}
    for name in [f'seed{s}' for s in protocol['seeds']]:
        paired[name]={}
        for param in ['alpha','beta']:
            truth=data[param].numpy()
            def per_case(p):
                covered=((truth>=p[param+'_lo90'].numpy())&(truth<=p[param+'_hi90'].numpy())).reshape(len(a),-1).mean(1)
                mse=((truth-p[param+'_mean'].numpy())**2).reshape(len(a),-1).mean(1)
                return covered,mse
            pc,pm=per_case(preds[name]);oc,om=per_case(preds['previous'])
            paired[name][param]={}
            for label,diff in [('coverage_difference',pc-oc),('mse_difference',pm-om)]:
                paired[name][param][label]=float(diff.mean())
                paired[name][param][label+'_bootstrap95']=np.quantile(diff[boot].mean(1),[.025,.975]).tolist()
    summary={}
    for param in ['alpha','beta']:
        summary[param]={}
        for field in ['rmse','coverage90','mean_interval_width','interval_score90']:
            values=[all_metrics[f'seed{s}'][param][field] for s in protocol['seeds']]
            summary[param][field]={'mean':float(np.mean(values)),'sd_across_3_seeds':float(np.std(values,ddof=1)),'min':min(values),'max':max(values),'values':values}
    results={'models':all_metrics,'repeat_summary':summary,'paired_vs_previous':paired}
    (OUT/'metrics.json').write_text(json.dumps(results,indent=2));(OUT/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
    np.savez_compressed(OUT/'test_data.npz',**{k:v.numpy() for k,v in data.items()})
    (OUT/'evaluation_complete.json').write_text(json.dumps({'checkpoint_hashes_unchanged':all(digest(path)==locks[name]['sha256'] for name,(_,path) in arms.items()),'test_seed':340001,'default_checkpoint_unchanged':'results_brownian/joint_alpha_curved/model.pt'},indent=2))
    plot(all_metrics,diagnostics,protocol)
    report(all_metrics,diagnostics,summary,locks,cutpoints,protocol)


def plot(results,diagnostics,protocol):
    names=list(results);labels=['Previous','Current','Seed 201','Seed 202','Seed 203']
    fig,axes=plt.subplots(1,3,figsize=(15,4.5))
    for ax,param in zip(axes[:2],['alpha','beta']):
        means=np.array([results[n][param]['coverage90'] for n in names])*100
        ci=np.array([results[n][param]['coverage95_ci'] for n in names])*100
        ax.errorbar(np.arange(5),means,yerr=np.maximum(0,np.stack([means-ci[:,0],ci[:,1]-means])),fmt='o',capsize=4)
        ax.axhline(90,color='black',ls='--');ax.set_xticks(np.arange(5),labels,rotation=25)
        ax.set(title=f'{param}: 90% interval coverage',ylabel='Coverage (%)',ylim=(50,100))
    for name in names[1:]:axes[2].plot([15,45,75,105],np.array(results[name]['beta']['coverage_by_30days'])*100,marker='o',label=name)
    axes[2].axhline(90,color='black',ls='--');axes[2].set(xlabel='Day-block midpoint',ylabel='Coverage (%)',title='Beta coverage by 30-day block');axes[2].legend(fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'stability.png',dpi=160);plt.close(fig)


def report(results,diagnostics,summary,locks,cutpoints,protocol):
    rows=[]
    for name,r in results.items():
        rows.append(f"|{name}|{r['alpha']['coverage90']:.2%}|{r['beta']['coverage90']:.2%}|{r['alpha']['rmse']:.5f}|{r['beta']['rmse']:.5f}|")
    group_rows=[]
    names=[f'seed{s}' for s in protocol['seeds']]
    for category in ['case_total','peak_day','true_alpha_evaluation_only']:
        for group,entry in diagnostics[names[0]][category].items():
            ac=[diagnostics[n][category][group]['alpha_coverage90'] for n in names]
            bc=[diagnostics[n][category][group]['beta_coverage90'] for n in names]
            if entry['n']:
                group_rows.append(f"|{category}|{group}|{entry['n']}|{np.mean(ac):.2%}|{np.mean(bc):.2%}|")
    blocks=np.mean([results[n]['beta']['coverage_by_30days'] for n in names],axis=0)
    text='''# 联合 α/β(t) VAE：三个训练随机种子的重复实验

## 实验范围和信息隔离

重复的是新版 curved 联合后验训练阶段，三次均从同一个冻结的旧 coupled 权重开始，不是整条历史训练流程从零独立重复。新增网络初始化、训练抽样/排列及模拟训练病例均使用不同随机数。架构、先验、固定物理参数、优化器、学习率计划和预算保持不变：各160轮，每轮2048条新病例，16次ELBO抽样。alpha是未知且疫情内恒定的恢复率；beta为Brownian log轨迹，无温度输入。

每次只按同一512条验证病例的ELBO选权重。三个权重全部锁定并记录哈希后，才生成2048条新测试疫情（340001），所有模型在相同疫情上比较。真实参数仅用于测试评分和诊断，不用于训练、校准或模型选择。全部重复结果均报告，未选最好种子，未更换当前默认模型，未根据测试结果重训。

旧模型 previous 和当前已部署版本 current 在同一新测试集上重评。三个重复共享同一测试集，不能把它们当6144条独立测试疫情。下列覆盖率95%区间以整条疫情bootstrap计算，详细结果见metrics.json。三个种子的极差反映本次训练波动，不能当成总体置信区间。

## 同一新测试集结果

|模型|α 90%覆盖率|β逐日90%覆盖率|α RMSE|β RMSE|
|---|---:|---:|---:|---:|
'''+ '\n'.join(rows)+f'''

三个重复的α覆盖率范围：{summary['alpha']['coverage90']['min']:.2%}–{summary['alpha']['coverage90']['max']:.2%}；β覆盖率范围：{summary['beta']['coverage90']['min']:.2%}–{summary['beta']['coverage90']['max']:.2%}。

β在第1–30、31–60、61–90、91–120天的三种子平均覆盖率分别为：{', '.join(f'{v:.2%}' for v in blocks)}。这是边际逐日覆盖，不是整条轨迹同时覆盖。

## 预先确定的分组诊断

病例总数的低/中/高分组阈值仅来自验证病例：{cutpoints}。峰值日期以观测病例最大值的首次出现定义；多峰或平坦序列需谨慎解释。真实alpha分组仅用于评估说明，不是可提供给编码器的特征。所有分组为描述性分析，未进行多重检验校正，小组样本少时不能作强结论。尤其按真实alpha分组后，不应要求每组的贝叶斯区间都恰好覆盖90%；这里用它描述收缩和漏覆盖的位置，不能直接据此调整区间。

|分组方式|组别|疫情数|三种子平均α覆盖率|三种子平均β覆盖率|
|---|---|---:|---:|---:|
'''+ '\n'.join(group_rows)+'''

区间宽度、同时惩罚漏覆盖和过宽的区间评分、相对previous的配对bootstrap差值、漏在上/下界方向，分别见metrics.json和diagnostics.json。不能仅以覆盖率变高判断模型改进。

本轮只验证固定先验与生成机制下、共享旧权重的训练阶段稳定性；尚未证明真实数据性能或模型误设下的可靠性。仍采用完整120天病例进行回顾性平滑，而非在线滤波。默认预测权重保持原curved版本。
'''
    (OUT/'REPORT.md').write_text(text)

if __name__=='__main__':main()

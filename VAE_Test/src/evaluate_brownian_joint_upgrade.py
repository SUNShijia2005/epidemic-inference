"""Final paired test after checkpoint selection. Never updates model weights."""
import hashlib,json,time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import brownian_joint_flexible as J
import brownian_joint_coupled as C
import brownian_joint_curved as F
from brownian_joint_elbo import objective as gaussian_objective

@torch.no_grad()
def metrics(data,p,boot):
    out={}
    for parameter in ['alpha','beta']:
        truth=data[parameter];mean=p[parameter+'_mean'];lo=p[parameter+'_lo90'];hi=p[parameter+'_hi90']
        covered=((truth>=lo)&(truth<=hi)).float()
        per_case=covered.reshape(len(truth),-1).mean(1).numpy()
        score=hi-lo+20*(lo-truth).clamp_min(0)+20*(truth-hi).clamp_min(0)
        out[parameter]={'rmse':(truth-mean).square().mean().sqrt().item(),'coverage90':covered.mean().item(),
            'coverage95_ci':np.quantile(per_case[boot].mean(1),[.025,.975]).tolist(),
            'mean_interval_width':(hi-lo).mean().item(),'interval_score90':score.mean().item()}
        if parameter=='alpha':out[parameter]['correlation']=float(np.corrcoef(truth,mean)[0,1])
        else:out[parameter]['coverage_by_30days']=[covered[:,i:i+30].mean().item() for i in range(0,120,30)]
    return out

@torch.no_grad()
def score(model,backend,y):
    objective=F.objective if backend is F else gaussian_objective
    with torch.random.fork_rng():
        torch.manual_seed(210003)
        return sum(objective(model,b,256).item()*len(b) for b in y.split(16))/len(y)

def main():
    torch.set_num_threads(1)
    out=Path('results_brownian/joint_alpha_upgrade')
    out.mkdir(exist_ok=False)
    arms={'previous':(C,Path('results_brownian/joint_alpha_coupled/model.pt')),
          'flexible':(J,Path('results_brownian/joint_alpha_flexible/model.pt')),
          'curved':(F,Path('results_brownian/joint_alpha_curved/model.pt'))}
    models={};scores={};digests={}
    yv=J.simulate(512,210001)['y']
    for name,(backend,path) in arms.items():
        if name!='previous':
            sel=json.loads((path.parent/'selection.json').read_text())
            assert sel['test_generated'] is False
            assert hashlib.sha256(path.read_bytes()).hexdigest()==sel['checkpoint_sha256']
        ck=torch.load(path,weights_only=False);m=backend.Model();m.load_state_dict(ck['model']);m.eval()
        models[name]=m;scores[name]=score(m,backend,yv)
        digests[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    winner=min(scores,key=scores.get)
    print('Validation-only selection:',scores,winner,flush=True)
    # Check numerical quadrature on counts-only validation before any test data.
    numerical={}
    small=yv[:16]
    p128=F.predict(models['curved'],small,quadrature=128)
    p256=F.predict(models['curved'],small,quadrature=256)
    numerical['max_interval_relative_difference_128_vs_256']=max(float(((p128[k]-p256[k]).abs()/p256[k].clamp_min(1e-8)).max()) for k in ['beta_lo90','beta_hi90'])
    selection={'validation_scores_256_draws':scores,'validation_seed':210001,'mc_seed':210003,
        'winner':winner,'checkpoint':str(arms[winner][1]),'checkpoint_sha256':digests,
        'test_generated':False,'test_seed':220001,'test_size':2048,'numerical_validation':numerical}
    (out/'selection.json').write_text(json.dumps(selection,indent=2))
    # Weights and model choice now frozen. Test truths only enter metrics below.
    data=J.simulate(2048,220001)
    rng=np.random.default_rng(220002);boot=rng.integers(0,len(data['y']),(1000,len(data['y'])))
    results={};predictions={}
    for name,(backend,path) in arms.items():
        t=time.perf_counter()
        p=backend.predict(models[name],data['y'],quadrature=256) if backend is F else backend.predict(models[name],data['y'])
        results[name]=metrics(data,p,boot);results[name]['prediction_seconds']=time.perf_counter()-t;predictions[name]=p
        np.savez_compressed(out/(name+'_predictions.npz'),**{k:v.numpy() for k,v in p.items()})
        print(name,results[name],flush=True)
    results['alpha_prior_mean_rmse']=(data['alpha']-np.exp(J.ALPHA_M+.5*J.ALPHA_S**2)).square().mean().sqrt().item()
    (out/'metrics.json').write_text(json.dumps(results,indent=2))
    np.savez_compressed(out/'test_data.npz',**{k:v.numpy() for k,v in data.items()})
    selection['test_generated']=True
    (out/'evaluation_record.json').write_text(json.dumps(selection,indent=2))
    fig,axes=plt.subplots(2,3,figsize=(13,8));a=data['alpha'].numpy()
    for ax,name in zip(axes[0,:2],['previous',winner]):
        ax.scatter(a,predictions[name]['alpha_mean'],s=5,alpha=.2)
        ax.plot([a.min(),a.max()],[a.min(),a.max()],'k--')
        ax.set(xlabel='True recovery rate alpha',ylabel='Posterior mean',title=name)
    axes[0,2].plot(data['y'][0]);axes[0,2].set(title='First held-out epidemic',xlabel='Day',ylabel='Reported cases')
    for i,ax in enumerate(axes[1]):
        p=predictions[winner];ax.plot(data['beta'][i],color='black',label='Truth')
        ax.plot(predictions['previous']['beta_mean'][i],ls='--',color='tab:orange',label='Previous')
        ax.plot(p['beta_mean'][i],color='tab:blue',label=winner)
        ax.fill_between(np.arange(120),p['beta_lo90'][i],p['beta_hi90'][i],alpha=.2)
        ax.set(title=f'Fixed test example {i+1}',xlabel='Day',ylabel='Beta')
    axes[1,0].legend();fig.tight_layout();fig.savefig(out/'comparison.png',dpi=160);plt.close(fig)
    rows=[]
    for name in arms:
        for parameter in ['alpha','beta']:
            r=results[name][parameter]
            rows.append(f"|{name}|{parameter}|{r['rmse']:.5f}|{r['coverage90']:.2%}|{r['mean_interval_width']:.5f}|{r['interval_score90']:.5f}|")
    report="""# 未知 α 与 β(t)：不使用参数真值的 VAE 改进

α 是每条疫情内恒定的未知恢复率，β(t) 是120天 Brownian log 轨迹。没有温度输入。仍固定 rho=0.1、负二项 k=10、人口100000、I0=20、log-beta 日波动0.05；这不是同时估计全部疫情参数的模型。

## 改进内容

flexible：新增整段病例全局编码器，学习后验均值、对角精度及 alpha-beta 相关方向。精度基底从 I+UUᵀ 放宽为 diag(d(y))+UUᵀ，仍为联合高斯。

curved：进一步加入 alpha 到 beta 的中心化二次剪切，表达弯曲的参数相关关系。变换雅可比行列式为1，KL仍精确计算。没有改变 SIR 解码器、先验、ELBO权重或区间分位数。

## 信息隔离与模型选择

编码器只读取病例。训练、验证只使用病例似然及预先定义的先验，不读取真 alpha/beta、隐藏感染人数、无噪声病例均值、MCMC教师或校准结果。输入标准化来自旧训练病例；旧权重也是病例ELBO训练所得。预测使用120天完整病例，属于回顾性平滑，不是在线滤波。

两候选各160轮，每轮2048条新模拟病例（种子200000–200159），使用同一验证病例集210001，以64抽样的验证ELBO选择各自权重。再以256抽样的验证ELBO在原模型及两候选间选择。锁定权重哈希及选择结果后才生成2048条新测试疫情220001。真实参数只由此评估脚本算分和绘图，不用于训练、调区间或选择模型。

## 同一新测试集结果

|模型|参数|RMSE↓|90%区间覆盖率|平均宽度|90%区间评分↓|
|---|---|---:|---:|---:|---:|
"""+'\n'.join(rows)+f"""

验证负 ELBO（越低越好）：{scores}。选中 {winner}。

区间评分同时惩罚过宽与漏掉真值；beta覆盖率为逐日边际覆盖，并非整条轨迹同时覆盖。覆盖率95%bootstrap区间按整条疫情计算，见metrics.json。图固定展示前3条beta轨迹。

曲线后验的均值使用解析公式，分位数通过一维数值积分计算，没有运行SIR或逐病例优化。128/256阶积分的验证差异：{numerical}。相关的KL、梯度、变换雅可比、零曲率退化关系均有数值检查。

仅单训练种子、同机制模拟；新增网络和额外训练共同作用，不能把收益全部归因于结构。仍需如实看待未达90%的覆盖率，不代表精确后验或真实数据性能。
"""
    (out/'REPORT.md').write_text(report)

if __name__=='__main__':main()

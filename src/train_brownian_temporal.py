"""Matched extra-training budgets for old MLP and temporal encoder, ELBO only."""
import json,time,copy
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import brownian_beta_vae as B
import brownian_precision_vae as P
import brownian_temporal_vae as T
from brownian_fast_elbo import objective
OUT=Path('results_brownian/temporal')
EPOCHS=100

@torch.no_grad()
def validation(m,y):
    with torch.random.fork_rng():
        torch.manual_seed(130002)
        return sum(objective(m,b,32).item()*len(b) for b in y.split(32))/len(y)

def main():
    if OUT.exists():raise FileExistsError(OUT)
    OUT.mkdir(parents=True);torch.set_num_threads(1)
    original=torch.load('results_brownian/precision/model.pt',weights_only=False)
    protocol={'epochs':EPOCHS,'curves_per_epoch':2048,'train_seeds':[131000,131099],'validation_seed':130001,
        'test_seed':130003,'test_size':2048,'draws':16,'batch':64,'model_seed':133,'lr':.0003,
        'objective':'ordinary observation ELBO only','beta_labels':False,'MCMC_teacher':False,'calibration':False,
        'inference':'one encoder forward; no per-case optimization','posterior':'Gaussian precision I+UU.T rank24',
        'selection':'minimum validation negative ELBO including initial model, before test generation'}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    val=B.simulate(512,130001)['y'];baseline=P.Model();baseline.load_state_dict(original['model']);baseline.eval()
    initial_score=validation(baseline,val);models={'original':baseline};scores={'original':initial_score}
    for arm in ['continued_mlp','temporal']:
        torch.manual_seed(133)
        if arm=='temporal':
            model=T.Model();model.base.load_state_dict(original['model']);params=model.temporal.parameters()
        else:model=P.Model();model.load_state_dict(original['model']);params=model.net.parameters()
        parameters=list(params);opt=torch.optim.Adam(parameters,lr=.0003)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00002)
        dest=OUT/arm;dest.mkdir();best=initial_score;history=[];start=time.time()
        def save(ep):
            torch.save({'model':model.state_dict(),'epoch':ep,'validation':best,'architecture':arm,
                'protocol':protocol},dest/'model.pt')
        save(0)
        # Same permutations and Monte Carlo stream across arms.
        torch.manual_seed(134)
        for epoch in range(EPOCHS):
            model.train();y=B.simulate(2048,131000+epoch)['y'];total=0
            for ix in torch.randperm(len(y)).split(64):
                loss=objective(model,y[ix],16)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite ELBO')
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(parameters,10);opt.step();total+=loss.item()*len(ix)
            sched.step()
            if epoch%10==0 or epoch==EPOCHS-1:
                model.eval();score=validation(model,val)
                row={'epoch':epoch+1,'training_negative_elbo':total/len(y),'validation_negative_elbo':score,'seconds':time.time()-start}
                history.append(row);print(arm,row,flush=True)
                if score<best:best=score;save(epoch+1)
                (dest/'history.json').write_text(json.dumps(history,indent=2))
        ck=torch.load(dest/'model.pt',weights_only=False);model.load_state_dict(ck['model']);model.eval();models[arm]=model;scores[arm]=best
    winner=min(scores,key=scores.get)
    (OUT/'selection.json').write_text(json.dumps({'validation_scores':scores,'winner':winner,'test_not_yet_generated':True},indent=2))
    data=B.simulate(2048,130003);truth=data['beta'];preds={};metrics={}
    rng=np.random.default_rng(130004);bootstrap=rng.integers(0,2048,(500,2048))
    for arm,m in models.items():
        # One forward per inference batch; covariance propagation only, no SIR at inference.
        start=time.perf_counter();p=P.predict(m,data['y']);elapsed=time.perf_counter()-start;preds[arm]=p
        cover=((truth>=p['beta_lo90'])&(truth<=p['beta_hi90'])).float()
        metrics[arm]={'beta_rmse':(truth-p['beta_mean']).square().mean().sqrt().item(),
            'coverage90':cover.mean().item(),'width90':(p['beta_hi90']-p['beta_lo90']).mean().item(),
            'coverage95_ci':np.quantile(cover.mean(1).numpy()[bootstrap].mean(1),[.025,.975]).tolist(),
            'coverage_by_30days':[cover[:,i:i+30].mean().item() for i in range(0,120,30)],'predict_seconds_2048':elapsed}
        np.savez_compressed(OUT/(arm+'.npz'),**{k:v.numpy() for k,v in p.items()})
    np.savez_compressed(OUT/'test_data.npz',**{k:v.numpy() for k,v in data.items()})
    (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics,indent=2),flush=True)
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for i,ax in enumerate(axes.flat):
        p=preds[winner];ax.plot(truth[i],color='black',label='True beta');ax.plot(preds['original']['beta_mean'][i],ls='--',color='tab:orange',label='Original encoder')
        ax.plot(p['beta_mean'][i],color='tab:blue',label=winner);ax.fill_between(np.arange(120),p['beta_lo90'][i],p['beta_hi90'][i],alpha=.2)
        ax.set(title=f'Test curve {i+1}',xlabel='Day',ylabel='Beta')
    axes.flat[0].legend(fontsize=7);fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
    rows='\n'.join(f"|{k}|{v['beta_rmse']:.5f}|{v['coverage90']:.2%}|{v['width90']:.5f}|" for k,v in metrics.items())
    (OUT/'REPORT.md').write_text(f'''# VAE编码器正式改进：一次前向推断

保留Brownian log β先验、固定其他物理参数、SIR解码器、秩24精度高斯后验和普通ELBO。新增膨胀卷积时序编码器，读取病例水平、相邻变化、局部平滑值、累计病例、时间位置以及旧编码器初值，直接输出轨迹中心与精度因子的修正。所有附加输入均由病例或固定时间网格计算，无额外观测信息。

旧权重作为冻结初始网络；新时序网络由普通ELBO训练。预测只是固定计算图的一次前向传播，不运行SIR、不做优化、不读取MCMC或真值、不使用校准器。训练中的C++函数仅加速原SIR似然和梯度，已与PyTorch逐项核对，不做采样或教师指导。

同预算对照：原MLP继续训练与新时序网络各100轮，每轮同一批2048条新病例、相同排列和Monte Carlo流、16次抽样、批量64。优化设置相同；参数数量和墙钟时间不同。验证集512条（130001）只按负ELBO选权重，并包括原模型。验证分数：{scores}；选中：{winner}。之后才生成2048条新测试曲线（130003），真实β仅用于评价。

|模型|β RMSE↓|90%原始区间覆盖率|平均宽度|
|---|---:|---:|---:|
{rows}

所有结果均来自一次编码器推断。没有真值校准、MCMC后处理或逐病例优化。图固定显示前6条测试曲线。结果仍是单训练种子、同机制模拟，不能证明真实数据表现或准确后验。参见metrics.json中的分时段覆盖率、曲线bootstrap区间及批量推断时间。
''')

if __name__=='__main__':main()

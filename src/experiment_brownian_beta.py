"""Train, select on validation ELBO, and evaluate once on an independent test set."""
import argparse,json,time
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import brownian_beta_vae as B

@torch.no_grad()
def validate(model,y):
    with torch.random.fork_rng():
        torch.manual_seed(73002)
        return sum(B.elbo(model,b,16).item()*len(b) for b in y.split(64))/len(y)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--epochs',type=int,default=60)
    ap.add_argument('--train-size',type=int,default=2048)
    ap.add_argument('--test-size',type=int,default=512)
    ap.add_argument('--out',default='results_brownian/pilot')
    a=ap.parse_args()
    if min(a.epochs,a.train_size,a.test_size)<1:raise ValueError('Sizes and epochs must be positive')
    out=Path(a.out)
    if (out/'model.pt').exists():raise FileExistsError('Choose a fresh output directory to preserve previous results')
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.manual_seed(73)
    train=B.simulate(a.train_size,71001)['y'];val=B.simulate(256,71002)['y']
    model=B.Model();model.fit_scaler(train)
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=.00005)
    best=float('inf');history=[];start=time.time()
    for epoch in range(a.epochs):
        model.train();total=0
        for ix in torch.randperm(len(train)).split(64):
            loss=B.elbo(model,train[ix])
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10);opt.step()
            total+=loss.item()*len(ix)
        sched.step()
        if epoch%5==0 or epoch==a.epochs-1:
            model.eval();score=validate(model,val)
            row={'epoch':epoch+1,'negative_elbo_train':total/len(train),'negative_elbo_validation':score,'seconds':time.time()-start}
            history.append(row);print(row,flush=True)
            if score<best:
                best=score
                torch.save({'model':model.state_dict(),'epoch':epoch+1,'validation_negative_elbo':score,
                    'config':vars(a),'fixed':{'alpha':B.ALPHA,'rho':B.RHO,'sigma_beta':B.SIGMA,'k':B.H.NB_K,
                    'population':B.H.N_POP,'I0':B.H.I0,'days':B.DAYS,'dt':1,'substeps':B.H.SUBSTEP},
                    'seeds':{'train':71001,'validation':71002,'test':71003,'model':73},
                    'objective':'ordinary observation ELBO; no trajectory labels','inference':'full-series smoothing'},out/'model.pt')
            (out/'history.json').write_text(json.dumps(history,indent=2))
    ck=torch.load(out/'model.pt',weights_only=False);model.load_state_dict(ck['model']);model.eval()
    test=B.simulate(a.test_size,71003)
    before=time.perf_counter();p=B.predict(model,test['y']);duration=time.perf_counter()-before
    truth=test['beta'];est=p['beta_mean'];covered=(truth>=p['beta_lo90'])&(truth<=p['beta_hi90'])
    t=torch.arange(B.DAYS);prior_var=B.INITIAL_SD**2+B.SIGMA**2*t
    prior_mean=torch.exp(B.LOG_INITIAL+.5*prior_var)
    prior_lo=torch.exp(B.LOG_INITIAL-1.644853627*prior_var.sqrt());prior_hi=torch.exp(B.LOG_INITIAL+1.644853627*prior_var.sqrt())
    metrics={'selected_epoch':ck['epoch'],'test_size':a.test_size,'beta_rmse':(est-truth).square().mean().sqrt().item(),
        'log_beta_rmse':(est.log()-truth.log()).square().mean().sqrt().item(),
        'pointwise_90_coverage':covered.float().mean().item(),'mean_90_width':(p['beta_hi90']-p['beta_lo90']).mean().item(),
        'prior_only_rmse':(prior_mean-truth).square().mean().sqrt().item(),
        'prior_only_90_coverage':((truth>=prior_lo)&(truth<=prior_hi)).float().mean().item(),
        'encoder_seconds_total':duration,'training_seconds':time.time()-start,
        'coverage_by_30_days':[covered[:,i:i+30].float().mean().item() for i in range(0,120,30)]}
    np.savez_compressed(out/'predictions.npz',**{k:v.numpy() for k,v in p.items()},**{k:v.numpy() for k,v in test.items()})
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    fig,axes=plt.subplots(2,3,figsize=(13,7),sharex=True)
    for i,ax in enumerate(axes.flat):
        if i>=len(truth):
            ax.set_visible(False);continue
        ax.plot(truth[i],color='black',label='True beta')
        ax.plot(est[i],color='tab:blue',label='Posterior mean')
        ax.fill_between(np.arange(120),p['beta_lo90'][i],p['beta_hi90'][i],alpha=.25,label='Pointwise 90% interval')
        ax.set(title=f'Test curve {i+1}',xlabel='Day',ylabel='Transmission rate')
    axes.flat[0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'beta_recovery.png',dpi=160);plt.close(fig)
    report=f'''# Brownian log β：第一轮可行性实验

β 不使用温度输入。log β 的初值 ~ N(log(0.35), 0.25²)，之后每日增量 ~ N(0, 0.05²)。β 在每日内分段恒定。
固定 α=0.2、ρ=0.1、k=10、人口100000、初始感染20；120天，每天两个 Euler 子步。随机波动幅度固定已知。

编码器输入完整病例序列；输出120个标准化初值/增量的高斯后验（对角协方差加秩8修正），通过累加得到相关的轨迹后验。属于回顾性 smoothing。SIR 机制解码器不学习额外残差。
训练只使用病例似然和普通 ELBO，真轨迹只用于测试；验证 ELBO 选择 epoch {ck['epoch']}。训练/验证/测试种子71001/71002/71003；同种子重复评价不算新的独立测试。

- 独立测试曲线：{a.test_size}
- β 逐日 RMSE：{metrics['beta_rmse']:.5f}
- 不看病例的先验均值 RMSE：{metrics['prior_only_rmse']:.5f}
- 逐日90%区间覆盖率：{metrics['pointwise_90_coverage']:.2%}
- 平均区间宽度：{metrics['mean_90_width']:.5f}
- 每30天覆盖率：{metrics['coverage_by_30_days']}

图中展示预先固定的前6条测试曲线，不挑选最佳案例。区间为逐日边际区间，不是整条轨迹同时置信带。
这是单种子、小规模、生成与拟合机制相同的可行性实验；尚未比较 particle smoother、检验数值积分精度或模型误设，不能据此声称后验准确或优于粒子方法。流行结束后病例信息减少，β 可能主要由先验决定。
'''
    (out/'REPORT.md').write_text(report)
    print(json.dumps(metrics,indent=2),flush=True)

if __name__=='__main__':main()

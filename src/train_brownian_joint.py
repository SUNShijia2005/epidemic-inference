"""Train unknown alpha jointly with beta(t), observation ELBO only."""
import json,time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import brownian_joint_vae as J
import brownian_temporal_vae as OLD
from brownian_joint_elbo import objective
OUT=Path('results_brownian/joint_alpha')

@torch.no_grad()
def validation(m,y):
    with torch.random.fork_rng():
        torch.manual_seed(183002)
        return sum(objective(m,b,32).item()*len(b) for b in y.split(32))/len(y)

def main():
    if OUT.exists():raise FileExistsError(OUT)
    OUT.mkdir(parents=True);torch.set_num_threads(1);torch.manual_seed(181)
    model=J.Model();oldck=torch.load('results_brownian/temporal_repeat/seed157/model.pt',weights_only=False)
    state={k:v for k,v in oldck['model'].items() if k not in ['A','eye']}
    missing=model.load_state_dict(state,strict=False)
    assert set(missing.missing_keys)=={'A','eye','alpha_head.0.weight','alpha_head.0.bias','alpha_head.2.weight','alpha_head.2.bias'}
    protocol={'architecture':'joint_alpha_temporal','unknowns':['beta_0:119','alpha'],
        'alpha_prior':'log(alpha) ~ N(log(0.2),0.2^2); one unknown constant per epidemic',
        'beta_prior':'same Brownian log beta as previous','fixed':{'rho':.1,'k':10,'population':100000,'I0':20,'sigma_beta':.05},
        'posterior':'joint Gaussian in 121 whitened coordinates, precision I+UU.T rank24; includes beta-alpha dependence',
        'epochs':80,'train_per_epoch':2048,'train_seeds':[182000,182079],'validation_seed':183001,'validation_size':512,
        'test_seed':183003,'test_size':2048,'objective':'ordinary observation ELBO only','truth_labels':False,
        'MCMC_teacher':False,'calibration':False,'inference':'one forward, no per-case optimization',
        'warm_start':'previous beta encoder; alpha head initialized at prior'}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    yv=J.simulate(512,183001)['y'];params=list(model.temporal.parameters())+list(model.alpha_head.parameters())
    opt=torch.optim.Adam(params,lr=.0003);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,80,eta_min=.00002)
    best=float('inf');history=[];start=time.time()
    for epoch in range(80):
        model.train();y=J.simulate(2048,182000+epoch)['y'];total=0
        for ix in torch.randperm(len(y)).split(64):
            loss=objective(model,y[ix],16)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,10);opt.step();total+=loss.item()*len(ix)
        sched.step()
        if epoch%10==0 or epoch==79:
            model.eval();v=validation(model,yv)
            row={'epoch':epoch+1,'train_negative_elbo':total/len(y),'validation_negative_elbo':v,'seconds':time.time()-start}
            history.append(row);print(row,flush=True)
            if v<best:
                best=v;torch.save({'model':model.state_dict(),'architecture':'joint_alpha_temporal','epoch':epoch+1,'validation':v,'protocol':protocol},OUT/'model.pt')
            (OUT/'history.json').write_text(json.dumps(history,indent=2))
    ck=torch.load(OUT/'model.pt',weights_only=False);model.load_state_dict(ck['model']);model.eval()
    (OUT/'selection.json').write_text(json.dumps({'epoch':ck['epoch'],'validation':best,'test_not_yet_generated':True}))
    data=J.simulate(2048,183003);p=J.predict(model,data['y'])
    previous=OLD.Model();previous.load_state_dict(oldck['model']);previous.eval();old=OLD.predict(previous,data['y'])
    truth=data['beta'];a=data['alpha'];coverage=((truth>=p['beta_lo90'])&(truth<=p['beta_hi90'])).float()
    metrics={'beta_rmse':(truth-p['beta_mean']).square().mean().sqrt().item(),'beta_coverage90':coverage.mean().item(),
        'beta_width90':(p['beta_hi90']-p['beta_lo90']).mean().item(),
        'beta_coverage_by_30days':[coverage[:,i:i+30].mean().item() for i in range(0,120,30)],
        'alpha_rmse':(a-p['alpha_mean']).square().mean().sqrt().item(),
        'alpha_correlation':float(np.corrcoef(a.numpy(),p['alpha_mean'].numpy())[0,1]),
        'alpha_coverage90':((a>=p['alpha_lo90'])&(a<=p['alpha_hi90'])).float().mean().item(),
        'alpha_width90':(p['alpha_hi90']-p['alpha_lo90']).mean().item(),
        'alpha_prior_mean_rmse':(a-np.exp(J.ALPHA_M+.5*J.ALPHA_S**2)).square().mean().sqrt().item(),
        'mean_abs_beta_alpha_log_correlation':p['beta_alpha_log_correlation'].abs().mean().item(),
        'fixed_alpha_old_model_on_same_variable_alpha_data':{'beta_rmse':(truth-old['beta_mean']).square().mean().sqrt().item(),
            'beta_coverage90':((truth>=old['beta_lo90'])&(truth<=old['beta_hi90'])).float().mean().item(),
            'note':'misspecified alpha=.2 baseline, not an equal-information model comparison'}}
    (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics,indent=2),flush=True)
    np.savez_compressed(OUT/'test_data.npz',**{k:v.numpy() for k,v in data.items()});np.savez_compressed(OUT/'predictions.npz',**{k:v.numpy() for k,v in p.items()})
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    axes[0].scatter(a,p['alpha_mean'],s=5,alpha=.25);lim=[min(a.min(),p['alpha_mean'].min()).item(),max(a.max(),p['alpha_mean'].max()).item()]
    axes[0].plot(lim,lim,'k--');axes[0].set(xlabel='True alpha',ylabel='Posterior mean alpha',title='Unknown constant alpha: 2048 test epidemics')
    axes[1].plot(truth[0],color='black',label='True beta');axes[1].plot(p['beta_mean'][0],label='Joint VAE');axes[1].fill_between(np.arange(120),p['beta_lo90'][0],p['beta_hi90'][0],alpha=.2)
    axes[1].set(xlabel='Day',ylabel='Beta',title='First test curve (not selected)');axes[1].legend();fig.tight_layout();fig.savefig(OUT/'recovery.png',dpi=160);plt.close(fig)
    (OUT/'REPORT.md').write_text(f'''# 未知alpha与Brownian beta(t)的联合VAE

现在每条疫情的alpha未知，但在该疫情内保持常数。先验log(alpha)~N(log(0.2),0.2²)，沿用历史模型的alpha先验。beta(t)仍为Brownian log轨迹。rho=0.1、k=10、人口100000、初始感染20、beta波动幅度0.05仍已知。没有温度输入。

编码器直接输出121维联合高斯近似后验（120个beta初值/增量坐标和1个alpha坐标），精度矩阵I+UUᵀ的alpha行可与beta行相关，非两个独立后验。时序编码器和新增alpha输出头共同训练，旧初始网络冻结。SIR解码器使用抽样得到的未知alpha，不再使用固定0.2。

训练只用病例ELBO，不使用真实参数标签、MCMC教师或区间校准。新病例一次前向得到beta和alpha后验摘要及log尺度相关性。训练80轮，每轮2048条新模拟曲线；验证512条只按ELBO选第{ck['epoch']}轮，之后才生成2048条新测试曲线。

- beta轨迹RMSE：{metrics['beta_rmse']:.5f}
- beta逐日90%区间覆盖率：{metrics['beta_coverage90']:.2%}
- alpha RMSE：{metrics['alpha_rmse']:.5f}
- alpha相关性：{metrics['alpha_correlation']:.4f}
- alpha90%区间覆盖率：{metrics['alpha_coverage90']:.2%}
- 不看病例的alpha先验均值RMSE：{metrics['alpha_prior_mean_rmse']:.5f}

固定alpha旧模型在相同未知alpha数据上的结果保存在metrics.json，只是错误固定alpha的对照；不能把此前已知alpha数据上的覆盖率与本轮直接比较。本轮仅单训练种子和同机制模拟，beta与alpha更容易混淆，不能保证可识别性或准确后验。
''')

if __name__=='__main__':main()

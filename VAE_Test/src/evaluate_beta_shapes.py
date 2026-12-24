"""Frozen counts-only VAE on two prespecified out-of-prior beta trajectories."""
from pathlib import Path
import hashlib,json,math
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import brownian_beta_vae as B
import brownian_joint_vae as J
import brownian_joint_attention as A

OUT=Path('results_brownian/beta_shapes_20261014')
CHECKPOINT=Path('results_brownian/joint_iwae_20261013/wake/model.pt')
SEED=1550001

def observation_mean(beta,alpha):
    return (B.RHO*B.H.sir_incidence(torch.ones_like(alpha),alpha,beta_mod=beta)).clamp_min(1e-6)

def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=False)
    digest=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    protocol={'checkpoint':str(CHECKPOINT),'sha256':digest,'seed':SEED,'k':.5,'days':120,
      'sine':'0.5*sin(pi*t/119), t=0..119; endpoints exactly zero',
      'step':'0.5 for 30<=t<90, zero otherwise',
      'alpha':'one draw from unchanged LogNormal(log(0.2),0.2), shared by both cases',
      'observations':'existing deterministic SIR and negative-binomial reporting model, mean floor 1e-6',
      'inference_inputs':['reported counts only'],'training':False,'selection':'both predefined examples shown; no resampling',
      'interpretation':'out-of-prior shape stress test, not in-distribution recovery benchmark; posterior beta strictly positive'}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    g=torch.Generator().manual_seed(SEED)
    alpha=(J.ALPHA_M+J.ALPHA_S*torch.randn(1,generator=g)).exp().repeat(2)
    t=torch.arange(120,dtype=torch.float32)
    sine=.5*torch.sin(math.pi*t/119);sine[0]=sine[-1]=0
    step=torch.where((t>=30)&(t<90),.5,0.)
    beta=torch.stack([sine,step])
    # Check that this explicit-beta adapter is exactly the existing generator on supported paths.
    w=torch.randn(3,121,generator=g)
    torch.testing.assert_close(observation_mean(B.log_path(w[:,:120]).exp(),(J.ALPHA_M+J.ALPHA_S*w[:,120]).exp()),J.observation_mean(w),rtol=0,atol=0)
    assert beta.min()==0 and torch.all(beta[1,:30]==0) and torch.all(beta[1,90:]==0)
    mean=observation_mean(beta,alpha)
    torch.manual_seed(SEED+999)
    y=torch.distributions.NegativeBinomial(total_count=B.H.NB_K,logits=mean.log()-math.log(B.H.NB_K)).sample()
    np.save(OUT/'counts.npy',y.numpy())
    np.savez_compressed(OUT/'test_data.npz',beta=beta.numpy(),alpha=alpha.numpy(),mean=mean.numpy(),y=y.numpy())
    ck=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)
    assert ck['architecture']=='joint_alpha_attention'
    model=A.Model();model.load_state_dict(ck['model']);model.eval()
    pred={k:v.numpy() for k,v in A.predict(model,y).items()}
    for v in pred.values(): assert np.isfinite(v).all()
    assert np.all(pred['beta_lo90']<=pred['beta_mean']) and np.all(pred['beta_mean']<=pred['beta_hi90'])
    np.savez_compressed(OUT/'predictions.npz',**pred)
    metrics={}
    for i,name in enumerate(['sine','step']):
        truth=beta[i].numpy();pm=pred['beta_mean'][i]
        metrics[name]={'beta_rmse':float(np.sqrt(np.mean((pm-truth)**2))),
          'beta_pointwise_coverage90':float(np.mean((truth>=pred['beta_lo90'][i])&(truth<=pred['beta_hi90'][i]))),
          'alpha_true':float(alpha[i]),'alpha_mean':float(pred['alpha_mean'][i]),
          'reported_case_total':int(y[i].sum()),'nonzero_days':int((y[i]>0).sum()),
          'beta_estimate_day0':float(pm[0]),'beta_estimate_day60':float(pm[60]),'beta_estimate_day119':float(pm[-1])}
    (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
    ymax=max(.56,float(pred['beta_hi90'].max())*1.06)
    for i,ax in enumerate(axs):
        ax.fill_between(t,pred['beta_lo90'][i],pred['beta_hi90'][i],color='#2196a5',alpha=.2,label='90% posterior interval')
        ax.plot(t,pred['beta_mean'][i],color='#168b97',lw=2,label='VAE estimate')
        ax.plot(t,beta[i],color='#26384a',lw=2,drawstyle='steps-post' if i else 'default',label='True beta')
        ax.set(title=['Sine: 0 → k → 0','Step: 0 → k → 0'][i],xlabel='Time (days)',xlim=(0,119),ylim=(0,ymax))
        ax.grid(alpha=.16)
    axs[0].set_ylabel(r'$\beta(t)$ (per day)')
    fig.suptitle('Beta trajectories | Existing VAE, no retraining',fontsize=16,y=.99)
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.09,1,.94))
    for ext in ['png','pdf']:fig.savefig(OUT/f'beta_trajectories.{ext}',dpi=220)
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4.2))
    for i,ax in enumerate(axs):
        ax.plot(t,mean[i],color='#26384a',label='Expected reported cases')
        ax.scatter(t,y[i],s=13,color='#168b97',label='Observed cases')
        ax.set(title=['Sine beta','Step beta'][i],xlabel='Time (days)',ylabel='Reported cases per day');ax.grid(alpha=.16)
    axs[0].legend(frameon=False);fig.tight_layout()
    fig.savefig(OUT/'reported_cases.png',dpi=180);plt.close(fig)
    assert digest==hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    print(json.dumps(metrics,indent=2))

if __name__=='__main__':main()

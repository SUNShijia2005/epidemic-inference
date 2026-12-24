"""Joint posterior R(t)=beta(t)/alpha; no susceptible-fraction adjustment."""
import json,math
from pathlib import Path
import numpy as np,torch
from scipy.special import ndtr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import brownian_joint_attention as A
import brownian_joint_conditional as C
ROOT=Path('results_brownian/alpha_priority_20261013/confirmation');OUT=ROOT/'reproduction';OUT.mkdir(exist_ok=True)
@torch.no_grad()
def predict_ratio(model,y,days):
 nodes,weights=np.polynomial.hermite.hermgauss(256);weights/=np.sqrt(np.pi);z=np.sqrt(2)*nodes;out=[]
 for batch in torch.as_tensor(y,dtype=torch.float32).split(16):
  mu,L,k,s=model(batch);cov=torch.cholesky_inverse(L)
  lm=C.B.log_path(mu[:,:120]).double().numpy()[:,days];lv=(model.A@cov@model.A.T).diagonal(dim1=-2,dim2=-1).double().numpy()[:,days]
  v=cov[:,120,120].double().numpy()[:,None];cross=(model.A@cov[:,:,120,None]).squeeze(-1).double().numpy()[:,days]
  kp=(k@model.A[:,:120].T).double().numpy()[:,days];s=s.double().numpy()[:,days]
  # Conditional on alpha deviation t, subtract log alpha from log beta.
  am=C.ALPHA_M+C.ALPHA_S*mu[:,120].double().numpy()[:,None]
  residual=np.maximum(lv-cross**2/v,1e-12);t=np.sqrt(v)[...,None]*z
  locations=(lm-am)[...,None]+(cross/v-C.ALPHA_S)[...,None]*t+kp[...,None]*(t*t-v[...,None])
  sd=np.sqrt(residual)[...,None]*np.exp(s[...,None]*np.tanh(z))
  mean=(np.exp(locations+.5*sd*sd)*weights).sum(-1);bounds=[]
  for quantile in [.05,.95]:
   lo=(locations-10*sd).min(-1);hi=(locations+10*sd).max(-1)
   for _ in range(36):
    mid=(lo+hi)/2;cdf=(ndtr((mid[...,None]-locations)/sd)*weights).sum(-1);lo=np.where(cdf<quantile,mid,lo);hi=np.where(cdf>=quantile,mid,hi)
   bounds.append(np.exp((lo+hi)/2))
  out.append({'mean':mean,'lo90':bounds[0],'hi90':bounds[1]})
 return {k:np.concatenate([p[k] for p in out]) for k in out[0]}
def main():
 torch.set_num_threads(1);m=A.Model();m.load_state_dict(torch.load(ROOT.parent/'priority/model.pt',weights_only=False)['model']);m.eval();d=np.load(ROOT/'test_data.npz');truth=d['beta']/d['alpha'][:,None]
 p=predict_ratio(m,d['y'],[0,60]);traj=predict_ratio(m,d['y'][:3],np.arange(120));assert all(np.isfinite(v).all() for v in [*p.values(),*traj.values()]);assert np.all(p['lo90']<p['hi90'])
 np.savez_compressed(OUT/'predictions.npz',**p,trajectory_mean=traj['mean'],trajectory_lo90=traj['lo90'],trajectory_hi90=traj['hi90'])
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white'})
 fig,axs=plt.subplots(1,2,figsize=(10,5));fig.subplots_adjust(top=.70,bottom=.16,left=.09,right=.97,wspace=.26)
 fig.suptitle('Reproduction number recovery',fontsize=20,weight='bold',y=.97);fig.text(.5,.89,r'$R(t)=\beta(t)/\alpha$  |  Alpha-priority VAE candidate  |  4,096 test simulations',ha='center',fontsize=11,color='#526579');metrics={}
 for j,(ax,day) in enumerate(zip(axs,[0,60])):
  t=truth[:,day];est=p['mean'][:,j];corr=np.corrcoef(t,est)[0,1];rmse=np.sqrt(np.mean((t-est)**2));coverage=np.mean((t>=p['lo90'][:,j])&(t<=p['hi90'][:,j]));metrics[str(day)]={'r':float(corr),'rmse':float(rmse),'coverage90':float(coverage)}
  low=max(0,min(t.min(),est.min())*.9);high=max(t.max(),est.max())*1.04
  ax.scatter(t,est,s=6,alpha=.20,color='#168b97',edgecolors='none',rasterized=True);ax.plot([low,high],[low,high],'--',color='#243b53',lw=1.5);ax.set(xlim=(low,high),ylim=(low,high),xlabel='True R',ylabel='Estimated posterior mean')
  ax.set_title(f'Day {day}\nr = {corr:.3f}  |  RMSE = {rmse:.3f}\n90% coverage = {coverage:.2%}',fontsize=11,pad=12);ax.grid(alpha=.15)
 fig.savefig(OUT/'R_parameter_recovery.png',dpi=220);fig.savefig(OUT/'R_parameter_recovery.pdf');plt.close(fig)
 fig,axs=plt.subplots(1,3,figsize=(14,4.7));fig.subplots_adjust(top=.73,bottom=.23,left=.065,right=.98,wspace=.25);fig.suptitle('Estimated reproduction-number trajectories',fontsize=20,weight='bold',y=.98);fig.text(.5,.89,r'$R(t)=\beta(t)/\alpha$  |  Alpha-priority VAE candidate  |  First three test cases',ha='center',fontsize=11,color='#526579')
 for i,ax in enumerate(axs):
  ax.fill_between(np.arange(120),traj['lo90'][i],traj['hi90'][i],color='#168b97',alpha=.18,label='90% interval');ax.plot(truth[i],color='#263e55',lw=1.6,label='True R');ax.plot(traj['mean'][i],color='#168b97',lw=1.7,label='Estimated R');ax.axhline(1,ls=':',color='#888888',lw=1);ax.set(title=f'Case {i+1}',xlabel='Day',ylabel='R',xlim=(0,119));ax.grid(alpha=.12)
 handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.025));fig.savefig(OUT/'R_trajectories.png',dpi=220);fig.savefig(OUT/'R_trajectories.pdf')
 (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2));(OUT/'README.md').write_text('R(t)=beta(t)/alpha, without S(t)/N. Joint conditional quadrature preserves alpha-beta dependence. Same frozen alpha-priority candidate and 4096 independent confirmation cases, seed1540001. No retraining. Trajectories show the first three cases without selection. Default production model remains unchanged.\n');print(metrics)
if __name__=='__main__':main()

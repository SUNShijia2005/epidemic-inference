"""Latest frozen model on the latest untouched test batch, seed 1430001."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path('results_brownian/joint_iwae_20261013');OUT=ROOT/'teacher_figures';OUT.mkdir(exist_ok=True)
TEAL='#168b97';NAVY='#243b53';GRAY='#53606d'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#666666','grid.color':'#dddddd','grid.alpha':.28,'figure.facecolor':'white','savefig.facecolor':'white'})
d=np.load(ROOT/'test_data.npz');p=np.load(ROOT/'wake_predictions.npz');metrics=json.loads((ROOT/'metrics.json').read_text())['wake']
fig,axs=plt.subplots(1,3,figsize=(14,6.3));fig.subplots_adjust(left=.075,right=.98,bottom=.30,top=.72,wspace=.30)
fig.text(.5,.948,'Parameter recovery on 2,048 held-out simulations',ha='center',fontsize=21,weight='bold')
fig.text(.5,.902,'Wake-trained VAE  |  Inference from reported cases only  |  No temperature input',ha='center',fontsize=12,color=GRAY)
panels=[(r'$\beta(0)$  |  Initial transmission rate','beta',0),(r'$\alpha$  |  Recovery rate','alpha',None),(r'$\beta(60)$  |  Transmission rate on day 60','beta',60)]
summary={}
for ax,(title,key,day) in zip(axs,panels):
 truth=d[key] if day is None else d[key][:,day]
 mean=p[key+'_mean'] if day is None else p[key+'_mean'][:,day]
 lo=p[key+'_lo90'] if day is None else p[key+'_lo90'][:,day]
 hi=p[key+'_hi90'] if day is None else p[key+'_hi90'][:,day]
 corr=np.corrcoef(truth,mean)[0,1];rmse=np.sqrt(np.mean((truth-mean)**2));coverage=np.mean((truth>=lo)&(truth<=hi))
 summary['alpha' if day is None else f'beta{day}']={'r':float(corr),'rmse':float(rmse),'coverage90':float(coverage)}
 lower=max(0,min(truth.min(),mean.min())*.9);upper=max(truth.max(),mean.max())*1.04
 ax.scatter(truth,mean,s=9,alpha=.22,color=TEAL,edgecolors='none',rasterized=True)
 ax.plot([lower,upper],[lower,upper],'--',color=NAVY,lw=1.5)
 ax.set(xlim=(lower,upper),ylim=(lower,upper),xlabel='True parameter value',ylabel='Estimated posterior mean')
 ax.text(0,1.25,title,transform=ax.transAxes,fontsize=12,weight='bold')
 ax.text(.5,1.07,f'r = {corr:.3f}  |  RMSE = {rmse:.4f}\n90% interval coverage = {coverage:.2%}',ha='center',transform=ax.transAxes,fontsize=10.5,color=GRAY,linespacing=1.5)
 ax.grid(True);ax.set_axisbelow(True);ax.tick_params(labelsize=10)
fig.legend(handles=[Line2D([],[],ls='',marker='o',color=TEAL,alpha=.4,label='One simulated epidemic'),Line2D([],[],ls='--',color=NAVY,label='Perfect agreement (y = x)')],loc='lower center',bbox_to_anchor=(.5,.165),ncol=2,frameon=False)
fig.text(.5,.132,f"Full 120-day beta trajectory: RMSE = {metrics['beta']['rmse']:.4f}  |  Pointwise 90% coverage = {metrics['beta']['coverage90']:.2%}",ha='center',fontsize=11,color=GRAY)
fig.text(.5,.088,'Latest independent test batch (seed 1430001). All 2,048 simulations are shown; model selected before testing.',ha='center',fontsize=9.7,color=GRAY)
fig.text(.5,.055,'Days 0 and 60 are fixed views. Parameter truths are used for evaluation only.',ha='center',fontsize=9.7,color=GRAY)
fig.text(.5,.022,'Raw VAE posterior intervals; no post-hoc weighting or truth-based calibration. 90% coverage is still not fully achieved.',ha='center',fontsize=9.5,color=GRAY)
fig.savefig(OUT/'01_parameter_recovery_latest.png',dpi=220)
fig.savefig(OUT/'01_parameter_recovery_latest.pdf')
summary['beta_path']=metrics['beta'];(OUT/'figure_metrics.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))

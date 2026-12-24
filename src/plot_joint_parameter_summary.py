"""Five recovery panels, same frozen candidate and confirmation cases."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path('results_brownian/alpha_priority_20261013/confirmation')
d=np.load(ROOT/'test_data.npz');p=np.load(ROOT/'priority_predictions.npz');r=np.load(ROOT/'reproduction/predictions.npz')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#68727c','figure.facecolor':'white','savefig.facecolor':'white'})
fig=plt.figure(figsize=(14,9.4))
# Three panels above, two centered below. No empty subplot or footnote block.
positions=[(.07,.55,.25,.245),(.385,.55,.25,.245),(.70,.55,.25,.245),(.225,.12,.25,.245),(.54,.12,.25,.245)]
fig.text(.5,.965,'Parameter recovery on 4,096 held-out simulations',ha='center',fontsize=22,weight='bold')
fig.text(.5,.925,r'Alpha-priority VAE candidate  |  Reported cases only  |  $R(t)=\beta(t)/\alpha$',ha='center',fontsize=12,color='#526579')
panels=[(r'$\beta(0)$  |  Initial transmission rate',d['beta'][:,0],p['beta_mean'][:,0],p['beta_lo90'][:,0],p['beta_hi90'][:,0]),(r'$\alpha$  |  Recovery rate',d['alpha'],p['alpha_mean'],p['alpha_lo90'],p['alpha_hi90']),(r'$\beta(60)$  |  Transmission rate on day 60',d['beta'][:,60],p['beta_mean'][:,60],p['beta_lo90'][:,60],p['beta_hi90'][:,60]),(r'$R(0)$  |  Initial reproduction number',d['beta'][:,0]/d['alpha'],r['mean'][:,0],r['lo90'][:,0],r['hi90'][:,0]),(r'$R(60)$  |  Reproduction number on day 60',d['beta'][:,60]/d['alpha'],r['mean'][:,1],r['lo90'][:,1],r['hi90'][:,1])]
panels=[panels[i] for i in [0,2,1,3,4]]
metrics={}
for pos,(title,truth,mean,lo,hi) in zip(positions,panels):
 ax=fig.add_axes(pos);corr=float(np.corrcoef(truth,mean)[0,1]);rmse=float(np.sqrt(np.mean((truth-mean)**2)));coverage=float(np.mean((truth>=lo)&(truth<=hi)))
 metrics[title]={'r':corr,'rmse':rmse,'coverage90':coverage}
 lower=max(0,min(truth.min(),mean.min())*.9);upper=max(truth.max(),mean.max())*1.04
 ax.scatter(truth,mean,s=6,alpha=.20,color='#168b97',edgecolors='none',rasterized=True);ax.plot([lower,upper],[lower,upper],'--',color='#243b53',lw=1.4)
 ax.set(xlim=(lower,upper),ylim=(lower,upper),xlabel='True parameter value',ylabel='Estimated posterior mean');ax.grid(alpha=.15);ax.set_axisbelow(True);ax.tick_params(labelsize=10)
 ax.set_title(title,fontsize=11.7,fontweight='bold',pad=49)
 ax.text(.5,1.065,f'r = {corr:.3f}  |  RMSE = {rmse:.4f}\n90% interval coverage = {coverage:.2%}',transform=ax.transAxes,ha='center',fontsize=10.5,color='#526579',linespacing=1.5)
fig.legend(handles=[Line2D([],[],ls='',marker='o',color='#168b97',alpha=.45,label='One simulated epidemic'),Line2D([],[],ls='--',color='#243b53',label='Perfect agreement (y = x)')],loc='lower center',bbox_to_anchor=(.5,.028),ncol=2,frameon=False,fontsize=12)
fig.savefig(ROOT/'all_parameter_recovery.png',dpi=220);fig.savefig(ROOT/'all_parameter_recovery.pdf');(ROOT/'all_parameter_figure_metrics.json').write_text(json.dumps(metrics,indent=2))

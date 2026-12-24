"""Clean three-panel recovery figure for the frozen alpha-priority candidate."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
r=Path('results_brownian/alpha_priority_20261013/confirmation');d=np.load(r/'test_data.npz');p=np.load(r/'priority_predictions.npz')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#666666','grid.color':'#dddddd','grid.alpha':.3,'figure.facecolor':'white','savefig.facecolor':'white'})
fig,axs=plt.subplots(1,3,figsize=(14,5.9));fig.subplots_adjust(left=.075,right=.98,bottom=.19,top=.70,wspace=.30)
fig.text(.5,.95,'Parameter recovery on 4,096 held-out simulations',ha='center',fontsize=21,weight='bold')
fig.text(.5,.902,'Alpha-priority VAE candidate  |  Reported cases only',ha='center',fontsize=12,color='#53606d')
summary={}
for ax,title,key,day in zip(axs,[r'$\beta(0)$  |  Initial transmission rate',r'$\alpha$  |  Recovery rate',r'$\beta(60)$  |  Transmission rate on day 60'],['beta','alpha','beta'],[0,None,60]):
 t=d[key] if day is None else d[key][:,day];m=p[key+'_mean'] if day is None else p[key+'_mean'][:,day];lo=p[key+'_lo90'] if day is None else p[key+'_lo90'][:,day];hi=p[key+'_hi90'] if day is None else p[key+'_hi90'][:,day]
 corr=float(np.corrcoef(t,m)[0,1]);rmse=float(np.sqrt(np.mean((t-m)**2)));cov=float(np.mean((t>=lo)&(t<=hi)));summary[key if day is None else key+str(day)]={'r':corr,'rmse':rmse,'coverage90':cov}
 lower=max(0,min(t.min(),m.min())*.9);upper=max(t.max(),m.max())*1.04
 ax.scatter(t,m,s=7,alpha=.19,color='#168b97',edgecolors='none',rasterized=True)
 ax.plot([lower,upper],[lower,upper],'--',color='#243b53',lw=1.5)
 ax.set(xlim=(lower,upper),ylim=(lower,upper),xlabel='True parameter value',ylabel='Estimated posterior mean');ax.grid(True);ax.set_axisbelow(True);ax.tick_params(labelsize=10)
 ax.text(0,1.25,title,transform=ax.transAxes,fontsize=12,weight='bold')
 ax.text(.5,1.07,f'r = {corr:.3f}  |  RMSE = {rmse:.4f}\n90% interval coverage = {cov:.2%}',ha='center',transform=ax.transAxes,fontsize=10.5,color='#53606d',linespacing=1.5)
fig.legend(handles=[Line2D([],[],ls='',marker='o',color='#168b97',alpha=.4,label='One simulated epidemic'),Line2D([],[],ls='--',color='#243b53',label='Perfect agreement (y = x)')],loc='lower center',bbox_to_anchor=(.5,.045),ncol=2,frameon=False)
fig.savefig(r/'parameter_recovery_clean.png',dpi=220);fig.savefig(r/'parameter_recovery_clean.pdf');(r/'figure_metrics.json').write_text(json.dumps(summary,indent=2));print(summary)

"""Shareable figures from frozen current-model test results; no fitting/selection."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path('results_brownian/joint_alpha_repeat')
OUT=ROOT/'teacher_figures'
TEAL='#168b97';NAVY='#243b53';PURPLE='#793f8e';ORANGE='#bf781b';GRAY='#53606d'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#666666','axes.labelsize':11,'axes.titlesize':13,'axes.titleweight':'bold','grid.color':'#dddddd','grid.alpha':.28,'figure.facecolor':'white','savefig.facecolor':'white'})

def style(ax):
    ax.grid(True);ax.set_axisbelow(True);ax.tick_params(labelsize=10)

def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=220)
    fig.savefig(OUT/(name+'.pdf'))
    plt.close(fig)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    d=np.load(ROOT/'test_data.npz');p=np.load(ROOT/'current_predictions.npz')
    metrics=json.loads((ROOT/'metrics.json').read_text())['models']['current']
    n=len(d['alpha']);t=np.arange(120)
    fig,axs=plt.subplots(1,3,figsize=(14,6.1));fig.subplots_adjust(left=.08,right=.98,bottom=.25,top=.72,wspace=.3)
    fig.text(.5,.945,f'Parameter recovery on {n:,} held-out simulations',ha='center',fontsize=21,weight='bold')
    fig.text(.5,.90,'Current curved-posterior VAE  |  Inference from reported cases only  |  No temperature input',ha='center',fontsize=12,color=GRAY)
    panels=[(r'$\beta(0)$  |  Initial transmission rate','beta',0),(r'$\alpha$  |  Recovery rate','alpha',None),(r'$\beta(60)$  |  Transmission rate on day 60','beta',60)]
    summaries={}
    for ax,(title,key,day) in zip(axs,panels):
        truth=d[key] if day is None else d[key][:,day]
        est=p[key+'_mean'] if day is None else p[key+'_mean'][:,day]
        lo=p[key+'_lo90'] if day is None else p[key+'_lo90'][:,day]
        hi=p[key+'_hi90'] if day is None else p[key+'_hi90'][:,day]
        corr=np.corrcoef(truth,est)[0,1];rmse=np.sqrt(np.mean((truth-est)**2));coverage=np.mean((truth>=lo)&(truth<=hi))
        summaries[title]={'r':float(corr),'rmse':float(rmse),'coverage90':float(coverage)}
        lower=max(0,min(truth.min(),est.min())*.9);upper=max(truth.max(),est.max())*1.04
        ax.scatter(truth,est,s=9,alpha=.22,color=TEAL,edgecolors='none',rasterized=True)
        ax.plot([lower,upper],[lower,upper],'--',color=NAVY,lw=1.5)
        ax.set(xlim=(lower,upper),ylim=(lower,upper),xlabel='True parameter value',ylabel='Estimated posterior mean')
        ax.text(0,1.25,title,transform=ax.transAxes,fontsize=12,weight='bold')
        ax.text(.5,1.07,f'r = {corr:.3f}  |  RMSE = {rmse:.4f}\n90% interval coverage = {coverage:.2%}',ha='center',transform=ax.transAxes,fontsize=10.5,color=GRAY,linespacing=1.5)
        style(ax)
    fig.legend(handles=[Line2D([],[],ls='',marker='o',color=TEAL,alpha=.4,label='One simulated epidemic'),Line2D([],[],ls='--',color=NAVY,label='Perfect agreement (y = x)')],loc='lower center',bbox_to_anchor=(.5,.135),ncol=2,frameon=False)
    fig.text(.5,.10,f"Full 120-day beta trajectory: RMSE = {metrics['beta']['rmse']:.4f}  |  Pointwise 90% coverage = {metrics['beta']['coverage90']:.2%}",ha='center',fontsize=11,color=GRAY)
    fig.text(.5,.055,'All 2,048 simulations are shown. Days 0 and 60 are fixed views, not a summary of the entire trajectory.',ha='center',fontsize=10,color=GRAY)
    fig.text(.5,.021,'Parameter truths are used for evaluation only. Raw posterior intervals; no truth-based calibration.',ha='center',fontsize=10,color=GRAY)
    save(fig,'01_parameter_recovery')

    fig,axs=plt.subplots(3,2,figsize=(13,11.5));fig.subplots_adjust(left=.09,right=.97,bottom=.18,top=.77,wspace=.28,hspace=.55)
    fig.text(.5,.956,'How the synthetic case data are generated',ha='center',fontsize=22,weight='bold')
    fig.text(.5,.918,'1. Draw random increments  →  2. Construct beta(t)  →  3. Simulate reported cases',ha='center',fontsize=12,color=GRAY)
    fig.text(.5,.875,r'$\log\beta_t=\log\beta_{t-1}+0.05\,\varepsilon_t,\quad\varepsilon_t\sim N(0,1)$',ha='center',fontsize=17)
    for i in range(2):
        fig.text(.31 if i==0 else .77,.817,f"Example {i+1}  |  Generating alpha = {d['alpha'][i]:.3f}",ha='center',fontsize=15,weight='bold')
        eps=np.diff(np.log(d['beta'][i]))/.05
        axs[0,i].plot(t[1:],eps,color=ORANGE,lw=1,alpha=.7);axs[0,i].axhline(0,color=GRAY,lw=.8,alpha=.6)
        axs[0,i].set(title='1  |  Brownian innovations',ylabel=r'$\varepsilon_t$',xlim=(0,119))
        axs[1,i].plot(t,d['beta'][i],color=PURPLE,lw=2)
        axs[1,i].set(title='2  |  True transmission rate',ylabel=r'$\beta(t)$ (per day)',xlim=(0,119))
        axs[2,i].plot(t,d['mean'][i],color=NAVY,lw=2)
        axs[2,i].scatter(t,d['y'][i],color=TEAL,s=13,alpha=.75,edgecolors='none')
        axs[2,i].set(title='3  |  SIR + reporting + observation noise',ylabel='Reported cases per day',xlabel='Time (days)',xlim=(0,119))
    for ax in axs.flat:style(ax)
    fig.legend(handles=[Line2D([],[],color=NAVY,lw=2,label='Expected reported cases'),Line2D([],[],ls='',marker='o',color=TEAL,label='Simulated observations')],loc='lower center',bbox_to_anchor=(.5,.096),ncol=2,frameon=False)
    fig.text(.5,.076,r'$\log\beta_0\sim N(\log 0.35,0.25^2)$;  $\log\alpha\sim N(\log 0.2,0.2^2)$;  alpha is constant within each epidemic.',ha='center',fontsize=10.5,color=GRAY)
    fig.text(.5,.049,'Reporting rate = 0.1; negative-binomial dispersion = 10; population = 100,000; initial infections = 20.',ha='center',fontsize=10,color=GRAY)
    fig.text(.5,.023,'First two held-out simulations, without selection. These are generating values, not fitted results; panel scales differ.',ha='center',fontsize=10,color=GRAY)
    save(fig,'02_data_generation')

    fig,axs=plt.subplots(2,3,figsize=(14,8.4));fig.subplots_adjust(left=.07,right=.98,bottom=.16,top=.82,wspace=.25,hspace=.35)
    fig.text(.5,.947,'Recovery of time-varying transmission rates',ha='center',fontsize=21,weight='bold')
    fig.text(.5,.902,'Current VAE  |  First six held-out epidemics, without selection  |  Reported cases only',ha='center',fontsize=12,color=GRAY)
    for i,ax in enumerate(axs.flat):
        ax.plot(t,d['beta'][i],color=NAVY,lw=1.7,label='True beta(t)')
        ax.plot(t,p['beta_mean'][i],color=TEAL,lw=1.8,label='Posterior mean')
        ax.fill_between(t,p['beta_lo90'][i],p['beta_hi90'][i],color=TEAL,alpha=.17,label='Pointwise 90% interval')
        ax.set(title=f'Test epidemic {i+1}',xlabel='Time (days)',ylabel=r'$\beta(t)$ (per day)',xlim=(0,119));style(ax)
    handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.07),ncol=3,frameon=False)
    fig.text(.5,.04,f"Across all {n:,} epidemics: beta RMSE = {metrics['beta']['rmse']:.4f}; pointwise 90% interval coverage = {metrics['beta']['coverage90']:.2%}.",ha='center',fontsize=10.5,color=GRAY)
    fig.text(.5,.014,'Intervals are marginal per day, not simultaneous trajectory bands. Full 120-day retrospective smoothing.',ha='center',fontsize=10,color=GRAY)
    save(fig,'03_trajectory_recovery')
    (OUT/'figure_metrics.json').write_text(json.dumps(summaries,indent=2))
    (OUT/'README.md').write_text('''# Figures of the current model for sharing\n\nSource: independent test set 340001 of joint_alpha_repeat (2048 outbreaks); current_predictions.npz belongs to the current default curved weights, not to the repetition with the best test result. Nothing was trained again, calibrated, or selected.\n\n1. 01_parameter_recovery: scatter plots of the initial β, the recovery rate α, and β on day 60 for all 2048 outbreaks; fixed days of β do not replace an evaluation of the whole path.\n2. 02_data_generation: the first two test simulations, fixed in advance, random increments→β(t)→SIR and noisy reported cases. This shows how the data are generated, not a fit.\n3. 03_trajectory_recovery: the first six test paths, fixed in advance, with the raw marginal 90% posterior intervals.\n\nEach comes as PNG and PDF. The current version has no temperature input and no κ parameter. Training and inference use only the cases; the true values of the simulation appear only in these evaluation figures.\n''')
    print(OUT.resolve());print(json.dumps(summaries,indent=2))

if __name__=='__main__':main()

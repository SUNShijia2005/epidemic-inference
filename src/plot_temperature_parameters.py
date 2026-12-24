"""Parameter recovery from the frozen latest test; no fitting or filtering."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT=Path(__file__).resolve().parents[1]

def main():
    out=ROOT/'results_temperature/curved/evaluation'
    result=json.loads((out/'evaluation.json').read_text())
    selected=result['selection']['selected']
    with np.load(out/'test_data.npz') as d:truth=d['theta'].copy()
    with np.load(out/f'{selected}.npz') as d:estimate=d['parameter_mean'].copy()
    if truth.shape!=estimate.shape or truth.shape[1]!=3:raise ValueError('Inconsistent parameter arrays')
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':13,'axes.spines.top':False,'axes.spines.right':False}):
        fig,axes=plt.subplots(1,3,figsize=(16,6.8))
        fig.subplots_adjust(left=.065,right=.975,bottom=.23,top=.73,wspace=.28)
        fig.suptitle('Parameter recovery on 2,000 held-out simulations',fontsize=24,fontweight='bold',y=.97)
        fig.text(.5,.902,'Latest curved-posterior model  |  Inference from reported cases and observed temperature',ha='center',fontsize=14,color='#475569')
        labels=[('beta0',r'$\beta_0$','Initial transmission rate'),('alpha',r'$\alpha$','Recovery rate'),('kappa',r'$\kappa$','Temperature effect')]
        for j,(ax,(key,symbol,description)) in enumerate(zip(axes,labels)):
            stats=result['models'][selected]['parameters'][key]
            actual_rmse=float(np.sqrt(np.mean((truth[:,j]-estimate[:,j])**2)))
            if not np.isclose(actual_rmse,stats['rmse'],rtol=1e-5):raise ValueError('Stored metrics do not match predictions')
            low=min(truth[:,j].min(),estimate[:,j].min());high=max(truth[:,j].max(),estimate[:,j].max())
            pad=.06*(high-low);low-=pad;high+=pad
            ax.scatter(truth[:,j],estimate[:,j],s=13,color='#087d95',alpha=.30,linewidths=0,rasterized=True,label='One simulated epidemic')
            ax.plot([low,high],[low,high],color='#172b4d',ls='--',lw=1.8,label='Perfect agreement (y = x)')
            ax.set(xlim=(low,high),ylim=(low,high),xlabel='True parameter value',ylabel='Estimated posterior mean')
            ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.15);ax.set_axisbelow(True)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5));ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.set_title(f'{symbol}  |  {description}',fontsize=15,fontweight='bold',pad=48)
            ax.text(.5,1.04,f'r = {stats["corr"]:.3f}   |   RMSE = {stats["rmse"]:.4f}\n90% interval coverage = {stats["cover90"]:.2%}',transform=ax.transAxes,ha='center',fontsize=12,color='#475569',linespacing=1.5)
        handles,labels=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.105),ncol=2,frameon=False,fontsize=13,markerscale=1.7)
        fig.text(.5,.076,'Each dot is one held-out simulation. All 2,000 are shown; closer to the dashed line means better recovery.',ha='center',fontsize=12,color='#475569')
        fig.text(.5,.037,'Known temperature-response law and reporting settings. Parameter truths are used for evaluation only.',ha='center',fontsize=12,color='#475569')
        fig.savefig(out/'parameter_recovery.png',dpi=300,facecolor='white')
        fig.savefig(out/'parameter_recovery.svg',facecolor='white')
        plt.close(fig)
    print('Saved latest parameter recovery figure; frozen predictions and metrics verified.')

if __name__=='__main__':main()

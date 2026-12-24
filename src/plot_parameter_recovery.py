"""Plot saved holdout predictions; no retraining or test-time fitting."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    folder=Path(__file__).resolve().parents[1]/'results_elbo/sampling_ablation/evaluation'
    result=json.loads((folder/'evaluation.json').read_text())
    name=result['selection']['selected']
    data=np.load(folder/(name+'.npz'))
    fig,axes=plt.subplots(1,3,figsize=(13,4.6),layout='constrained')
    for j,(key,label) in enumerate([('beta',r'$\beta$'),('alpha',r'$\alpha$'),('R0',r'$R_0=\beta/\alpha$')]):
        ax=axes[j];truth=data['truth'][:,j];mean=data['mean'][:,j]
        lo=min(truth.min(),mean.min());hi=max(truth.max(),mean.max());pad=.04*(hi-lo)
        limits=(lo-pad,hi+pad)
        ax.scatter(truth,mean,s=8,alpha=.35,color='#167d9a',edgecolors='none',rasterized=True)
        ax.plot(limits,limits,'--',color='#333333',lw=1.2,label='Ideal: estimate = truth')
        m=result['models'][name][key]
        ax.set(xlim=limits,ylim=limits,xlabel='Generating value',ylabel='Posterior mean',
               title=f"{label}\nCorrelation {m['corr']:.4f} | RMSE {m['rmse']:.5f}\n90% interval coverage {m['cover90']:.2%}")
        ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.15);ax.legend(fontsize=8,loc='upper left')
    fig.suptitle('Latest candidate: Hybrid SIR VAE | 2,000 new curves | test seed 13103\n'
                 'Unknown physical parameters: beta, alpha; known rho = 0.10, k = 10; one encoder pass',fontsize=11)
    fig.savefig(folder/'parameter_recovery.png',dpi=200)
    plt.close(fig)


if __name__=='__main__':main()

"""Readable plots and Chinese report from saved temperature experiment results."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import temperature_beta_vae as T

ROOT=Path(__file__).resolve().parents[1]/'results_temperature'


def generation_example():
    """Same first two training curves; presentation-only changes."""
    from matplotlib.ticker import MaxNLocator
    d=T.simulate(8000,41001)
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':13,
                         'axes.labelsize':13,'xtick.labelsize':12,'ytick.labelsize':12,
                         'axes.spines.top':False,'axes.spines.right':False}):
        fig,axes=plt.subplots(3,2,figsize=(15,12),sharex=True)
        fig.subplots_adjust(left=.085,right=.975,bottom=.16,top=.79,hspace=.48,wspace=.25)
        fig.suptitle('How the synthetic case data are generated',fontsize=25,fontweight='bold',y=.975)
        fig.text(.5,.932,'1. Specify temperature   →   2. Compute true β(t)   →   3. Simulate reported cases',
                 ha='center',fontsize=16,color='#334155')
        fig.text(.5,.895,r'$\beta(t)=\beta_0\,\exp\!\left[\kappa\,\frac{T(t)-T(0)}{10}\right]$',
                 ha='center',fontsize=20)
        day=np.arange(120)
        for j in range(2):
            theta=d['theta'][j].numpy()
            x=(axes[0,j].get_position().x0+axes[0,j].get_position().x1)/2
            relation='Higher temperature → lower β' if theta[2]<0 else 'Higher temperature → higher β'
            fig.text(x,.852,f'Example {j+1}  |  κ = {theta[2]:+.3f}',ha='center',fontsize=18,fontweight='bold')
            fig.text(x,.823,relation,ha='center',fontsize=13,color='#475569')
            axes[0,j].plot(day,d['temperature'][j],color='#c47217',lw=3)
            axes[0,j].set(title='1  |  Assumed temperature',ylabel='Temperature (°C)')
            axes[1,j].plot(day,d['beta'][j],color='#7c3c94',lw=3)
            axes[1,j].set(title='2  |  True transmission rate',ylabel='β(t) (per day)')
            axes[2,j].plot(day,d['mean'][j],color='#172b4d',lw=2.5,zorder=2,label='Expected reported cases')
            axes[2,j].scatter(day,d['y'][j],s=23,color='#00859b',alpha=.85,zorder=3,
                              edgecolors='white',linewidths=.35,label='Simulated observations')
            axes[2,j].set(title='3  |  SIR + reporting + observation noise',xlabel='Time (days)',ylabel='Reported cases per day')
            axes[2,j].set_ylim(bottom=-.10 if j==0 else -9)
            axes[2,j].yaxis.set_major_locator(MaxNLocator(integer=True,nbins=5))
            for ax in axes[:,j]:
                ax.set_xlim(0,120);ax.set_xticks(np.arange(0,121,20))
                ax.grid(axis='both',alpha=.16);ax.set_axisbelow(True)
                title=ax.get_title();ax.set_title('')
                ax.set_title(title,loc='left',fontsize=14,pad=10,fontweight='bold')
        handles,labels=axes[2,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.085),
                   ncol=2,frameon=False,fontsize=14,markerscale=1.4)
        fig.text(.5,.06,'Two independent simulations (first two training examples); each column uses its own vertical scales.',
                 ha='center',fontsize=12,color='#475569')
        fig.text(.5,.036,'These are generating values, not fitted results. Temperature effects are synthetic assumptions.',
                 ha='center',fontsize=12,color='#475569')
        fig.savefig(ROOT/'generation_example.png',dpi=300,facecolor='white')
        fig.savefig(ROOT/'generation_example.svg',facecolor='white')
        plt.close(fig)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--generation-only',action='store_true');a=ap.parse_args()
    import torch
    torch.set_num_threads(1)
    generation_example()
    if a.generation_only:return
    out=ROOT/'evaluation';result=json.loads((out/'evaluation.json').read_text())
    selected=str(result['selection']['selected_seed'])
    data=np.load(out/'test_data.npz');pred=np.load(out/f'predictions_seed{selected}.npz')
    fig,axes=plt.subplots(2,3,figsize=(14,7),layout='constrained',sharex=True)
    for i,ax in enumerate(axes.flat):
        ax.fill_between(np.arange(120),pred['beta_lo90'][i],pred['beta_hi90'][i],color='#4aa2b5',alpha=.25,label='90% pointwise interval')
        ax.plot(data['beta'][i],color='#222222',lw=1.6,label='True beta(t)')
        ax.plot(pred['beta_mean'][i],color='#087c96',lw=1.6,label='Estimated mean')
        ax.set(title=f"Test curve {i} | true kappa {data['theta'][i,2]:+.2f}",xlabel='Day',ylabel='beta(t) per day')
        ax.grid(alpha=.15)
        if i==0:ax.legend(fontsize=8)
    fig.suptitle('Recovering beta(t) from observed cases AND temperature\nFirst six untouched test curves, fixed indices | shared temperature law in generator and decoder',fontsize=12)
    fig.savefig(out/'beta_time_recovery.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4.4),layout='constrained')
    for j,(name,label) in enumerate([('beta0',r'$\beta_0$'),('alpha',r'$\alpha$'),('kappa',r'$\kappa$')]):
        truth=data['theta'][:,j];mean=pred['parameter_mean'][:,j];lo=min(truth.min(),mean.min());hi=max(truth.max(),mean.max())
        axes[j].scatter(truth,mean,s=7,alpha=.35,color='#167d9a',edgecolors='none')
        axes[j].plot([lo,hi],[lo,hi],'k--',lw=1)
        s=result['models'][selected]['parameters'][name]
        axes[j].set(title=f"{label}: correlation {s['corr']:.3f}\nRMSE {s['rmse']:.4f} | coverage {s['cover90']:.1%}",xlabel='Generating value',ylabel='Posterior mean')
        axes[j].set_aspect('equal',adjustable='box')
    fig.suptitle('Global parameters inferred from cases and observed temperature',fontsize=12)
    fig.savefig(out/'parameter_recovery.png',dpi=180);plt.close(fig)
    reconstruction=np.load(out/'example_reconstruction.npz')
    fig,axes=plt.subplots(2,3,figsize=(14,7),layout='constrained')
    for i,ax in enumerate(axes.flat):
        ax.fill_between(np.arange(120),reconstruction['lo90'][i],reconstruction['hi90'][i],color='#4aa2b5',alpha=.25,label='90% predictive interval')
        ax.plot(data['y'][i],'.',ms=3,color='#333333',label='Observed cases')
        ax.plot(reconstruction['mean'][i],color='#087c96',label='Posterior expected cases')
        ax.set(title=f'Test curve {i}',xlabel='Day',ylabel='Reported cases')
        if i==0:ax.legend(fontsize=8)
    fig.suptitle('Case reconstruction is an in-sample posterior predictive check, not a future forecast',fontsize=12)
    fig.savefig(out/'case_reconstruction.png',dpi=180);plt.close(fig)
    row=result['models'][selected];b=row['beta_path']
    text=['# Recovery experiment with temperature-driven β(t)','',
          '## Conclusion of this round','',
          'In simulations with an observed temperature and a known response formula, the model recovers part of the changes of the transmission rate, with a path error below that of the diagnostic control which replaces the true β(t) by a constant. But the nominal 90% daily intervals cover only about 77.5%, clearly too little, so the posterior cannot be called accurate. The recovery of α is also weaker than in the earlier, different task.',
          'The two training seeds give similar results; their validation means differ very little, so the chosen seed should not be read as reliably better than the other.',
          '',
          '## Question of the experiment','',
          'Given the case curve and the observed temperature, and with the same temperature relation in simulation and fitting, can the model recover a time-varying β(t)?',
          'This is not an experiment on recovering any β(t) from cases alone. The form of the temperature function is given in advance; the network does not discover an unknown temperature mechanism.',
          '', '## Model used','',
          'β(t) = β0 × exp[κ × (T(t) − T(0)) / 10]. The model estimates β0, α, and the temperature effect κ together; ρ=0.10, k=10 are known.',
          'When the temperature rises, κ>0 means a higher transmission rate and κ<0 a lower one. This is only a setting of the simulation, not a temperature law of real diseases.',
          'The neural network encoder returns a correlated three-dimensional Gaussian posterior; the temperature formula and the SIR model form a differentiable decoder. This control has no free neural residual as in the original hybrid and is not a model with daily latent variables z_t.',
          '', '## Data and separation in training','',
          '- 8,000 training curves, 800 validation curves; two training seeds with 200 epochs each.',
          '- Training uses only cases and temperature and learns with the ordinary ELBO, without parameter labels or a posterior teacher.',
          f"- The validation set chose the model with training seed {selected}; the 1,000 new test curves, seed 41003, were generated only after the choice had been recorded.",
          '- The test uses one pass of the encoder; the mean of β(t) and its daily marginal 90% intervals follow from an analytic transformation, without optimization at test time.',
          '', '## β(t) results on the new test','',
          f"- RMSE over all test days: {b['rmse']:.5f}; pooled correlation: {b['corr']:.4f}.",
          f"- 95% interval of the RMSE from a bootstrap over whole curves: [{b['rmse_bootstrap95'][0]:.5f}, {b['rmse_bootstrap95'][1]:.5f}].",
          f"- Actual coverage of the daily 90% intervals: {b['cover90']:.2%}.",
          f"- Median relative RMSE per curve: {b['median_relative_curve_rmse']:.2%} (RMSE of the curve divided by the true mean β).",
          f"- Median and 90th percentile of the RMSE per curve: {b['per_curve_rmse_quantiles'][1]:.5f}, {b['per_curve_rmse_quantiles'][2]:.5f}.",
          f"- RMSE of the change of log β relative to the first day: {b['log_relative_change_rmse']:.5f}.",
          f"- RMSE on days with at least 5 observed cases: {b['days_with_at_least_5_cases']['rmse']:.5f}.",
          f"- Direction of the temperature effect correct: {row['kappa_sign_accuracy_all']:.2%}; among the {row['count_abs_true_kappa_at_least_015']} curves with true |κ|≥0.15, {row['kappa_sign_accuracy_abs_true_at_least_015']:.2%}.",
          '', 'The pooled correlation reflects both the level of different curves and the change over time, so it is not evidence on its own that the time variation was recovered; κ, the error of the changes, and the figure of the paths are needed as well.',
          f"The best constant approximation of the true β(t) has an overall RMSE of {result['oracle_constant_beta_rmse']:.5f}. This constant is computed from the truth and used only in the evaluation; it is neither an answer given to the model nor a usable prediction.",
          f"The 95% interval of the MSE difference between the model and the best constant approximation, from a bootstrap over curves, is [{b['mse_minus_oracle_constant_bootstrap95'][0]:.6f}, {b['mse_minus_oracle_constant_bootstrap95'][1]:.6f}]; below zero means that the time-varying prediction has the smaller error. This is the uncertainty of the test sample and does not include all the variation from training again.",
          '', '## Recovery of the three unknowns','', '| Parameter | Correlation | RMSE | Bias | 90% coverage |', '|---|---:|---:|---:|---:|']
    for name,s in row['parameters'].items():text.append(f"| {name} | {s['corr']:.4f} | {s['rmse']:.5f} | {s['bias']:+.5f} | {s['cover90']:.2%} |")
    text+=['','## Results of the two training seeds','', '| Training seed | β(t) RMSE | β(t) coverage | α correlation | κ correlation |','|---|---:|---:|---:|---:|']
    for name,s in result['models'].items():text.append(f"| {name} | {s['beta_path']['rmse']:.5f} | {s['beta_path']['cover90']:.2%} | {s['parameters']['alpha']['corr']:.4f} | {s['parameters']['kappa']['corr']:.4f} |")
    text+=['','## Figures and limits of the interpretation','',
           '- [How the temperature generates the cases](../generation_example.png): the first two series of the original training set, with the temperature, the true β(t), and the cases.',
           '- [β(t) recovery of the paths](beta_time_recovery.png): the first six of the test set, not picked by how they look.',
           '- [Scatter plots of true and estimated parameters](parameter_recovery.png): β0, α, κ.',
           '- [Reconstruction of the cases](case_reconstruction.png): posterior predictive check in the same observation window, not a forecast.',
           '- The shading in the figure of the paths shows marginal credible intervals by day; it does not guarantee that the whole curve lies inside at once with 90% probability, and the time points are correlated.',
           '- The temperature is observed over the whole window and the form of the relation is known; real data, unknown temperature mechanisms, and cases alone were not tested.',
           '- The earlier two-parameter results are not presented as results of this experiment, and the original default weights were not replaced.',
           '', 'For the code and the settings fixed in advance, see the [experiment record](../PROTOCOL.md); for the raw metrics, see evaluation.json.']
    (out/'REPORT.md').write_text('\n'.join(text)+'\n')


if __name__=='__main__':main()

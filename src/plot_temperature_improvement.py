"""Plot all prespecified display cases and summarize the frozen new test."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    out=Path('results_temperature/improvement/evaluation')
    r=json.loads((out/'evaluation.json').read_text());selected=r['selection']['selected']
    d=np.load(out/'test_data.npz');old=np.load(out/'original.npz');new=np.load(out/f'{selected}.npz')
    fig,axes=plt.subplots(2,3,figsize=(14,7),sharex=True)
    t=np.arange(120)
    for i,ax in enumerate(axes.flat):
        ax.plot(t,d['beta'][i],color='black',label='True beta(t)',lw=2)
        ax.plot(t,old['beta_mean'][i],color='#d77931',ls='--',label='Original mean',lw=1.8)
        ax.plot(t,new['beta_mean'][i],color='#2471a3',label=f'{selected.capitalize()} mean',lw=1.8)
        ax.fill_between(t,new['beta_lo90'][i],new['beta_hi90'][i],color='#2471a3',alpha=.18,label='Selected 90% pointwise interval')
        ax.set(title=f'New test case {i+1}',xlabel='Day',ylabel='Transmission rate beta(t)');ax.grid(alpha=.15)
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False)
    fig.suptitle('Same new test cases: original versus validation-selected continuation\nObserved temperature; known response law; no parameter labels',fontsize=13)
    fig.tight_layout(rect=[0,.07,1,.92]);fig.savefig(out/'comparison.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for j,(ax,name) in enumerate(zip(axes,['beta0','alpha','kappa'])):
        truth=d['theta'][:,j];pred=new['parameter_mean'][:,j]
        ax.scatter(truth,pred,s=5,alpha=.25)
        lo=min(truth.min(),pred.min());hi=max(truth.max(),pred.max());ax.plot([lo,hi],[lo,hi],'k--')
        ax.set(xlabel='True parameter',ylabel='Posterior mean',title=f'{name}: r={r["models"][selected]["parameters"][name]["corr"]:.3f}');ax.grid(alpha=.15)
    fig.tight_layout();fig.savefig(out/'parameters.png',dpi=170);plt.close(fig)
    lines=['# Temperature and β(t): improvement experiment with correctness constraints','',
        '## Conclusion of this round','',
        'The validation set chose the version with newly simulated cases in every epoch. On the same new test curves, the RMSE of β(t) falls from 0.04541 to 0.04413 (about 2.8% lower) and the α correlation rises from 0.7745 to 0.7852. The 90% interval coverage rises from 79.48% to 80.46%, still clearly too low. This is a small improvement, not a complete solution, and not every curve is guaranteed to get better.','',
        '## What was done','',
        'The temperature formula, the SIR model, the priors, the noise, the encoder, and the ordinary ELBO stay the same. Three versions are compared: the original model, continued training on the original 8,000 case series, and training on 8,000 newly generated case series in every epoch. The last two both start from the original model and continue for 100 epochs with the same optimizer settings. The true parameters of the new cases serve only for the simulation; the training function receives only cases and temperature.','',
        'There is no supervision by true parameters, no posterior teacher, no optimization at test time, no widening of intervals by hand, and no model choice by test results.','',
        '## Choice on the validation set','',
        f'Chosen by the validation ELBO of cases and temperature only: **{selected}**. Lower loss (negative ELBO) is better. The 2,000 completely new test curves (seed 54003) were generated only after the choice and the hashes of the weights had been written to selection.json. This is not the test set of the original six panels.','',
        '| Version | Validation loss |','|---|---:|']
    names={'original':'Original model','fixed':'Continued on the original data','fresh':'New data in every epoch'}
    for n,v in r['selection']['validation_scores'].items():lines.append(f'| {names[n]} | {v["mean"]:.5f} |')
    lines+=['','## Results on the same new test data','','| Version | β(t) RMSE↓ | β(t) 90% interval coverage | α correlation | κ correlation | Direction of the temperature effect correct |','|---|---:|---:|---:|---:|---:|']
    for n,v in r['models'].items():lines.append(f'| {names[n]} | {v["beta_path"]["rmse"]:.5f} | {v["beta_path"]["cover90"]:.2%} | {v["parameters"]["alpha"]["corr"]:.4f} | {v["parameters"]["kappa"]["corr"]:.4f} | {v["kappa_sign_accuracy"]:.2%} |')
    if selected!='original':
        v=r['paired_vs_original'][selected];oldm=r['models']['original'];newm=r['models'][selected]
        lines+=['','## How certain is the improvement','',f'Difference of the mean squared error of β(t), chosen minus original model: {v["mse_difference"]:.7f}; 95% interval from a paired bootstrap over whole curves: {v["mse_difference_bootstrap95"]}. Negative values mean a smaller error.',f'The RMSE is smaller for {v["fraction_curves_lower_rmse"]:.2%} of the curves, so not every curve improves.',f'β(t) mean interval width: original model {oldm["average_band_width"]:.5f}, chosen model {newm["average_band_width"]:.5f}. The intervals come directly from the learned posterior and were not widened with the truth.']
    lines+=['','## Limits of the interpretation','',
        'The model still sees the temperature, and the formula of its effect is known; this is not the estimation of any β(t) from cases alone. The decoder is still the temperature formula plus the SIR model, without the free neural residual of the original hybrid.','',
        'The three-dimensional Gaussian posterior is an approximation. As long as the coverage is below 90%, it cannot be called an accurate posterior. The model may still be biased when the cases carry little information. This round has only one seed of continued training, and the bootstrap does not include the variation from training again.','',
        'The new test was evaluated only once, after the version had been chosen; the original model, the original report, and the default entry point for predictions were not overwritten. The data for continued training come from the same simulation mechanism, so the conclusions hold only for this synthetic distribution; real diseases were not tested.','',
        '## Figures','',
        '![First six new test curves: black = truth, orange = original estimate, blue = new estimate](comparison.png)','',
        '![Parameter estimates](parameters.png)','',
        'To reproduce, run in the project folder in this order: `python src/improve_temperature_beta.py --mode fixed`, `python src/improve_temperature_beta.py --mode fresh`, `python src/evaluate_temperature_improvement.py`, `python src/plot_temperature_improvement.py`. If an evaluation record exists, the evaluation script stops to protect the frozen choice. For predictions with your own checkpoint, see the options in `python run.py predict-temperature --help`.','']
    (out/'REPORT.md').write_text('\n'.join(lines))
if __name__=='__main__':main()

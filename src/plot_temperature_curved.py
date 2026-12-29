"""Report the frozen curved-family experiment without selecting display cases."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    out=Path('results_temperature/curved/evaluation');r=json.loads((out/'evaluation.json').read_text());sel=r['selection']['selected']
    names={'original':'Model of the previous round','gaussian':'Gaussian posterior, continued training','curved':'Curved posterior, continued training'}
    d=np.load(out/'test_data.npz');old=np.load(out/'original.npz');new=np.load(out/f'{sel}.npz')
    gauss=np.load(out/'gaussian.npz');curved=np.load(out/'curved.npz')
    delta=((curved['beta_mean']-d['beta'])**2).mean(1)-((gauss['beta_mean']-d['beta'])**2).mean(1)
    ix=np.random.default_rng(62004).integers(0,len(delta),(2000,len(delta)))
    attribution={'curved_minus_gaussian_mse':float(delta.mean()),'paired_bootstrap95':np.quantile(delta[ix].mean(1),[.025,.975]).tolist()}
    (out/'curvature_comparison.json').write_text(json.dumps(attribution,indent=2))
    fig,axes=plt.subplots(2,3,figsize=(14,7),sharex=True);t=np.arange(120)
    for i,ax in enumerate(axes.flat):
        ax.plot(t,d['beta'][i],color='black',lw=2,label='True beta(t)')
        ax.plot(t,old['beta_mean'][i],color='#d77931',ls='--',label='Previous model mean')
        ax.plot(t,new['beta_mean'][i],color='#2471a3',label=f'Selected ({sel}) mean')
        ax.fill_between(t,new['beta_lo90'][i],new['beta_hi90'][i],color='#2471a3',alpha=.18,label='Selected 90% pointwise interval')
        ax.set(title=f'New test case {i+1}',xlabel='Day',ylabel='Transmission rate beta(t)');ax.grid(alpha=.15)
    handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False)
    fig.suptitle('Posterior-family experiment: first six new test cases\nObserved temperature and known response law; no parameter labels',fontsize=13)
    fig.tight_layout(rect=[0,.07,1,.92]);fig.savefig(out/'comparison.png',dpi=170);plt.close(fig)
    oldm=r['models']['original'];newm=r['models'][sel];reduction=1-newm['beta_path']['rmse']/oldm['beta_path']['rmse']
    lines=['# Second round: a more flexible posterior','', '## Conclusion','',f'Chosen on the validation set: **{names[sel]}**. On the same 2,000 completely new test curves, the RMSE of β(t) is {reduction:.2%} lower than in the previous round; the actual coverage of the 90% intervals is {newm["beta_path"]["cover90"]:.2%}. A lower validation loss alone does not show that the recovery of the parameters is clearly better; see the paired evaluation.','',
    '## What changed in this round','',
    'The temperature formula, the SIR simulator and decoder, the priors, the noise, and the kind of input stay the same. Starting from the fresh weights of the previous round, a control with a Gaussian posterior and a candidate with a curved posterior are trained side by side, 100 epochs each with 8,000 new case series per epoch. Both have the same training data and optimizer settings. The candidate adds three coefficients that let the relations in the posterior of the parameters bend; with zero coefficients it equals the original Gaussian posterior exactly.','',
    'The Jacobian determinant of the new transformation is 1, so the entropy stays exact and the KL term of the ordinary ELBO follows from the fourth moments of a Gaussian. An independent numerical check of the density confirmed the formula; the model was not taught with true parameters or other posteriors.','',
    'The validation set uses only cases and temperature. The new test (seed 62003) was generated only after the choice and the hashes of the weights had been stored. Earlier test sets were not used for tuning, and there is no optimization at test time and no widening of intervals by hand. All results are for simulations with an observed temperature and a known temperature relation; the free neural residual of the original hybrid is not included.','',
    '## Results on the same new tests','',
    'The test set differs from that of the previous round, so the absolute RMSE here cannot be compared directly with the previous report. This batch has a few curves with very large errors; all are kept in the evaluation.','',
    '| Version | Validation loss↓ | β(t) RMSE↓ | β(t) 90% coverage | α correlation | κ correlation |','|---|---:|---:|---:|---:|---:|']
    for n,v in r['models'].items():lines.append(f'| {names[n]} | {r["selection"]["validation_scores"][n]["mean"]:.5f} | {v["beta_path"]["rmse"]:.5f} | {v["beta_path"]["cover90"]:.2%} | {v["parameters"]["alpha"]["corr"]:.4f} | {v["parameters"]["kappa"]["corr"]:.4f} |')
    mse_old=((old['beta_mean']-d['beta'])**2).mean(1);mse_new=((new['beta_mean']-d['beta'])**2).mean(1)
    tail={'previous_top5_squared_error_share':float(np.sort(mse_old)[-5:].sum()/mse_old.sum()),'selected_top5_squared_error_share':float(np.sort(mse_new)[-5:].sum()/mse_new.sum()),'previous_median_curve_rmse':float(np.median(np.sqrt(mse_old))),'selected_median_curve_rmse':float(np.median(np.sqrt(mse_new)))}
    (out/'tail_diagnostics.json').write_text(json.dumps(tail,indent=2))
    lines+=['',f'The mean interval width rises from {oldm["average_band_width"]:.5f} to {newm["average_band_width"]:.5f}; the wider intervals come from the posterior learned with the ELBO and were not enlarged afterwards with the answers.',f'The five worst curves of this batch contribute {tail["previous_top5_squared_error_share"]:.1%} of the total squared error of the previous model. The median RMSE per curve goes from {tail["previous_median_curve_rmse"]:.5f} to {tail["selected_median_curve_rmse"]:.5f}. These are descriptive checks after the evaluation and are not used to remove data or choose a model.','','## Paired comparison of the errors','', 'All differences are candidate minus previous round; a negative difference of the mean squared error means an improvement. The paired bootstrap resamples whole curves, since neighboring days are not independent samples.','']
    for n,v in r['paired_vs_original'].items():lines.append(f'- {names[n]}: difference of the mean squared error {v["mse_difference"]:.7f}, 95% interval {v["mse_difference_bootstrap95"]}; lower error on {v["fraction_curves_lower_rmse"]:.2%} of the curves.')
    lines+=['',f'Difference of the mean squared error, curved posterior minus Gaussian control with the same budget: {attribution["curved_minus_gaussian_mse"]:.7f}, paired 95% interval: {attribution["paired_bootstrap95"]}. If the interval contains 0, the improvement cannot be attributed clearly to the curved posterior.','','## Numerical limits and limits of interpretation','',
    'For the curved posterior, means and intervals are computed from 4,096 fixed Sobol normal draws; the encoder runs only once. Before the test they were compared with 16,384 draws on the first 16 validation series; for the differences see integration_check.json. The Gaussian model still uses analytic means and intervals. Posterior draws do not fit the answer with true parameters.','',
    'The intervals are marginal by day and do not guarantee simultaneous coverage of the whole curve. There is only one seed of continued training, and the bootstrap over the test does not include the variation from training. If the coverage is clearly below 90%, the posterior still cannot be called accurate. The old weights and reports are all kept.','',
    '## Comparison figure','', 'Black line: truth; orange dashed line: model of the previous round; blue line: model chosen by validation. The first six curves of the new test set are always shown, not picked by how they look.','', '![Old and new estimates](comparison.png)','',
    'To reproduce: `python run.py train-temperature-curved --mode gaussian` and `--mode curved`, then `python run.py evaluate-temperature-curved`, `python run.py plot-temperature-curved`. If a frozen evaluation exists, the evaluation script stops so that nothing is overwritten. Prediction: `python run.py predict-temperature-curved observations.npz`; the input contains only y and temperature.','']
    (out/'REPORT.md').write_text('\n'.join(lines))
if __name__=='__main__':main()

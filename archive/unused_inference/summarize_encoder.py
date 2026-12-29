"""Report frozen single-pass encoder test results without fitting anything."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

p=Path('results_encoder/direct');r=json.loads((p/'evaluation.json').read_text())
d=np.load(p/'test_predictions.npz')
fig,axes=plt.subplots(2,2,figsize=(9,8),layout='constrained')
for j,name in enumerate(['beta','alpha']):
    truth=d['truth'][:,j];pred=d['encoder_mean'][:,j];grid=d['grid_mean'][:,j]
    for i,x in enumerate([truth,grid]):
        ax=axes[i,j];low=min(x.min(),pred.min());high=max(x.max(),pred.max())
        ax.scatter(x,pred,s=12,alpha=.5,color='#246f91',edgecolors='none')
        ax.plot([low,high],[low,high],'--',color='#999',lw=1)
        ax.set_xlabel(('True ' if i==0 else 'Grid posterior mean ')+name+' (per day)')
        ax.set_ylabel('Encoder posterior mean (per day)')
        ax.set_title((name+f": r={r['metrics'][name]['corr']:.3f}, coverage={r['metrics'][name]['cover90']:.1%}") if i==0 else 'Agreement with numerical reference',fontsize=10)
        ax.set_aspect('equal',adjustable='box')
fig.suptitle('Single-pass encoder on 500 untouched test outbreaks\nKnown reporting multiplier and dispersion; constant-SIR control',fontsize=12)
fig.savefig(p/'single_pass_posterior.png',dpi=150);plt.close(fig)
md='''# Posterior directly from the encoder: independent test results

## Conclusion

The encoder runs only once and returns the joint Gaussian approximation of the posterior of β and α (in standardized log coordinates). At test time there is no SIR solution, no grid lookup, no optimization, and no weight update. Draws are taken only after the output, to compute the means and intervals of the parameters.

This is a pure SIR control with known fixed ρ=0.10, k=10. Training guided by numerical posteriors is a new method, not the original ELBO training, and it does not mean that the complete hybrid model with the neural residual has reached these metrics.

## Training and separation of the data

- Training: 12,000 curves, seed 3101. The curves alone are used to compute the mean and covariance of the SIR grid posterior; the true parameters of the simulation are not used as training labels.
- Validation: 1,000 curves, seed 3102. The model is chosen by the validation loss of the posterior distribution, not by the test results.
- Test: 500 curves, seed 3103, generated only after the model had been chosen. The true parameters are used only for the final scores; the grid is used only as a reference check after scoring.
- Each curve has 120 days, N=100,000, I0=20. The priors of β and α are the same as in the existing two-parameter diagnosis.
- The input contains both log(1+y) and sqrt(y) and keeps the 120 time positions; the statistics for the standardization come from the training set only.
- The encoder is an MLP with hidden layers 256→256→128. It returns two means and three Cholesky coefficients, which describe the width and correlation of the joint posterior.
- Training for 160 epochs with AdamW and cosine decay of the learning rate; epoch 159 was chosen by the validation loss of the distribution.

## Objective

On the training curves, the mean μg and covariance Σg of the numerical posterior are the target distribution, and the KL from its moment-matched Gaussian to the encoder Gaussian is minimized. For a Gaussian encoder, the gradient equals that of the cross-entropy from the numerical posterior to the encoder; the numerical posterior itself need not be Gaussian.

So this is not an ordinary regression on the true parameter values. The training objective also constrains the uncertainty and the correlation of the parameters. The recorded moment KL is the KL between moment-matched Gaussians, not the true KL of the complete non-Gaussian numerical posterior.

## Test results

| Parameter | Encoder correlation | Encoder RMSE | Encoder bias | Encoder 90% coverage | Grid correlation | Grid RMSE |
|---|---:|---:|---:|---:|---:|---:|
'''
for name in ['beta','alpha']:
 m=r['metrics'][name];g=r['reference'][name]
 md+=f"| {name} | {m['corr']:.3f} | {m['rmse']:.4f} | {m['bias']:+.4f} | {m['cover90']:.1%} | {g['corr']:.3f} | {g['rmse']:.4f} |\n"
md+='''
These are results on a new test set and cannot be compared directly with the 0.906 of the previous round on other test data.

## Is the posterior completely accurate?

No. The mean posterior standard deviation of α is '''+f"{r['reference']['alpha']['mean_encoder_sd']:.4f}, against {r['reference']['alpha']['mean_grid_sd']:.4f} in the numerical reference."+'''
Means and widths are fairly close, but average metrics do not show that the posterior of every curve is accurate.

'''
md+=f"β and α: the largest difference between the marginal cumulative distributions, averaged over all test curves, is {r['marginal_cdf_max_error_mean'][0]:.3f} and {r['marginal_cdf_max_error_mean'][1]:.3f}; its 90th percentile is {r['marginal_cdf_max_error_p90'][0]:.3f} and {r['marginal_cdf_max_error_p90'][1]:.3f}. Some curves therefore still have a clear error in the shape of the posterior.\n"
md+='''
The coverage of 92.8% is slightly above the target of 90% and should not be described as perfect calibration. So far there is only one training run and one test set of 500 curves; independent repetition is still needed.

## Check of the numerical reference

Training grid 301×301, range ±5; validation grid 401×401, range ±5.
The final test compares references of 501×501 with range ±5 and 751×751 with range ±6.
'''
md+=f"Largest change of a standardized posterior mean {r['grid_check']['max_mu_change']:.4g}; largest change of a covariance element {r['grid_check']['max_cov_change']:.4g}; largest posterior mass at the boundary of the fine grid {r['grid_check']['max_boundary_mass']:.3g}.\n"
md+='''
## Files for reproduction

- `encoder_posterior.py`: numerical posterior targets, training, and evaluation on the frozen test set.
- `tests/check_direct_encoder.py`: checks the grid computation and the loss, and that inference calls the encoder exactly once, never calls the SIR model/grid, and does not change the weights.
- `results_encoder/direct/encoder.pt`: weights and configuration chosen on the validation set.
- `results_encoder/direct/evaluation.json`: all metrics.
- `results_encoder/direct/test_predictions.npz`: test predictions and summary of the reference.
- `results_encoder/direct/training_targets.pt`: posterior targets for training/validation, without the test posteriors.

```bash
/opt/anaconda3/envs/epidemic/bin/python encoder_posterior.py train
/opt/anaconda3/envs/epidemic/bin/python encoder_posterior.py evaluate
/opt/anaconda3/envs/epidemic/bin/python summarize_encoder.py
```

If the method is changed later because of these test results, this test set becomes development data and the final evaluation needs new held-out data.
The model aligned with the original Colab and the notebook were not replaced. The files of this round were kept locally and had not been pushed to GitHub at the time.

![Single-pass encoder](single_pass_posterior.png)
'''
(p/'REPORT.md').write_text(md)
print(p/'REPORT.md')

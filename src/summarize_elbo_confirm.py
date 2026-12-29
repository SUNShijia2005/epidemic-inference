"""Report final untouched confirmation results, without changing models."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
p=Path('results_elbo/confirmation');r=json.loads((p/'evaluation.json').read_text());selection=r['selection']
labels={'previous_gaussian':'First stage, Gaussian Hybrid','selected_hybrid':'Validation-selected Hybrid','curved_matched':'Curved posterior + pure SIR'}
grid=r['constant_sir_grid'][-1]
md='''# Final confirmation with the ELBO only

## Training principles that did not change

- Training uses only the case curves, the priors, and the ELBO; the true β/α and numerical reference posteriors are never input.
- The hybrid decoder is kept: a neural network corrects β(t), which then enters the SIR model.
- The physical latent space contains only β and α; ρ=0.10, k=10 are known. The residual latent variable with 4 dimensions is used only for the neural correction.
- At test time the encoder is called only once, without curve-by-curve optimization and without weight updates. Posterior draws serve only to summarize the distribution.

## Evidence from the checks

First the code of the SIR/negative binomial/KL and its derivatives was checked; no clear error in a formula was found that would explain the old results.
The first stage trained on more observed data. The point estimates improved, but on the curves with seed 9103 the intervals were still too narrow.
These data therefore became a development record and no longer count as independent final evidence.

The second stage keeps the decoder and the ELBO and compares:

1. An invertible curved transformation added to the original two-dimensional Gaussian posterior, for a nonlinear dependence between β and α.
2. The same additional training budget with the Gaussian posterior.
3. The Gaussian posterior with an extra feature, the cumulative cases computed from the observations.

No training uses parameter labels or a posterior teacher. The Jacobian determinant of the curved transformation is 1 and the KL has a closed form;
it passed tests of the inverse, the Jacobian, an independent Monte Carlo computation of the density, and the gradients.

## Choice on the validation set

'''
md+=f"Chosen: `{selection['selected']}`. The choice uses the validation ELBO only; it was recorded before the final test curves were generated.\n\n| Candidate | Validation negative ELBO (smaller is better) | Additional epochs |\n|---|---:|---:|\n"
for name,a in selection['candidates'].items():md+=f"| {name} | {a['val_loss']:.5f} | {a['epoch']} |\n"
md+='''
## Results for α on new held-out data

Training 8,000 curves (7101), validation 500 (7102); final confirmation 1,000 (10103), with another seed than the test of the first stage.
First stage 160 epochs; the candidates of the second stage continue for 100 epochs each, and the weights are kept by the validation loss. The second stage estimates the ELBO with 8 antithetic random draws per curve; validation uses 32 draws.

| Method | Correlation | RMSE | Bias | 90% interval coverage |
|---|---:|---:|---:|---:|
'''
for name in labels:
 a=r['models'][name]['metrics']['alpha'];md+=f"| {labels[name]} | {a['corr']:.3f} | {a['rmse']:.4f} | {a['bias']:+.4f} | {a['cover90']:.1%} |\n"
a=grid['metrics']['alpha'];md+=f"| Pure SIR, grid reference | {a['corr']:.3f} | {a['rmse']:.4f} | {a['bias']:+.4f} | {a['cover90']:.1%} |\n"
md+='\n## All metrics of the chosen hybrid\n\n| Parameter | Correlation | RMSE | Bias | 90% coverage |\n|---|---:|---:|---:|---:|\n'
for name,a in r['models']['selected_hybrid']['metrics'].items():md+=f"| {name} | {a['corr']:.3f} | {a['rmse']:.4f} | {a['bias']:+.4f} | {a['cover90']:.1%} |\n"
md+=f"\nβ/α joint 90% region, coverage: {r['models']['selected_hybrid']['joint_cover90']:.1%}.\n"
md+='''
## What should not be overinterpreted

- An approximate posterior is not the exact posterior. A higher correlation with insufficient coverage is not a complete solution.
- With known fixed ρ and k, this round does not carry over directly to the original three-parameter Colab, an unknown reporting factor, or real epidemics.
- The numerical grid has no neural residual; it is a reference for the pure SIR only, not the complete posterior of the hybrid.
- The comparison of the first stage changes the encoder, the inputs, and the initialization at once; the improvement cannot be attributed to one of them.
- Another randomly initialized hybrid of the first stage is recorded in `results_elbo/final/`; the final candidate of the second stage has not been repeated with several training seeds.
- This round has no tests with interventions/misspecification, so it cannot be claimed that the neural network handles deviations in real data robustly.

## Stability of the numerical reference

'''
for g in r['constant_sir_grid']:
 md+=f"- {g['size']}×{g['size']}, range ±{g['span']}, largest boundary mass {g['max_boundary_mass']:.3g}"
 if 'max_mean_change' in g:md+=f", largest change of a mean relative to the previous grid {g['max_mean_change']:.3g}"
 md+='.\n'
md+='''
## Files and reproduction

- `train_elbo_only.py`: training of the first stage with the ordinary ELBO.
- `train_curved_elbo.py`: comparison of posterior shapes/training with the same budget in the second stage.
- `infer_elbo_only.py`: single entry point for inference with one pass of the encoder.
- `evaluate_elbo_confirm.py`: chooses by the validation results only, then runs the new held-out set.
- `tests/check_elbo_only.py`, `tests/check_curved_elbo.py`: tests of the formulas and of the inference.
- `results_elbo/confirmation/selection.json`: record of the choice made before the test.
- `results_elbo/confirmation/evaluation.json`: all metrics.

```bash
/opt/anaconda3/envs/epidemic/bin/python train_curved_elbo.py
/opt/anaconda3/envs/epidemic/bin/python train_curved_elbo.py --checkpoint results_elbo/matched/model.pt --out results_elbo/curved_matched
/opt/anaconda3/envs/epidemic/bin/python train_curved_elbo.py --freeze_curve --out results_elbo/continued_gaussian
/opt/anaconda3/envs/epidemic/bin/python train_curved_elbo.py --cumulative --freeze_curve --out results_elbo/cumulative_gaussian
/opt/anaconda3/envs/epidemic/bin/python evaluate_elbo_confirm.py
/opt/anaconda3/envs/epidemic/bin/python summarize_elbo_confirm.py
```

The first training stage has to be finished before the commands for continued training above can run. If the method is adjusted again because of this final held-out set, a new test set is needed.
The original Colab baseline is kept; the attempts with a posterior teacher and curve-by-curve optimization are not part of these results. This round had not been pushed to GitHub at the time.

![Final alpha comparison](alpha_confirmation.png)
'''
(p/'REPORT.md').write_text(md)
fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
a=np.load(p/'previous_gaussian.npz');b=np.load(p/'selected_hybrid.npz');gm=np.load(p/'grid_mean.npy')
truth=a['truth'][:,1];series=[a['mean'][:,1],b['mean'][:,1],gm[:,1]]
titles=['Previous Gaussian Hybrid','Selected Hybrid (ELBO only)','Constant-SIR grid reference']
lo=min(truth.min(),*(x.min() for x in series));hi=max(truth.max(),*(x.max() for x in series))
for ax,x,title in zip(axes,series,titles):
 ax.scatter(truth,x,s=9,alpha=.45,color='#267887',edgecolors='none');ax.plot([lo,hi],[lo,hi],'--',color='#888')
 ax.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='True alpha (per day)',ylabel='Posterior mean alpha (per day)')
 ax.set_aspect('equal');ax.set_title(title+f'\nr = {np.corrcoef(x,truth)[0,1]:.3f}',fontsize=10)
fig.suptitle('New holdout: 1,000 outbreaks; one-pass encoder, no parameter labels in training',fontsize=12)
fig.savefig(p/'alpha_confirmation.png',dpi=150);plt.close(fig)
print(p/'REPORT.md')

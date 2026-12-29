"""Final observation-only ELBO audit report, generated only from saved results."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
p=Path('results_elbo/final_holdout');r=json.loads((p/'evaluation.json').read_text());sel=r['selection'];chosen=sel['selected']
labels={'cnn':'Original convolutional encoder + Hybrid','gaussian':'Full-sequence encoder + Gaussian posterior','curved':'Full-sequence encoder + curved posterior','mixture':'Full-sequence encoder + two-component posterior'}
grid=r['constant_sir_reference'][-1]
md='''# α recovery: observed data only, ordinary ELBO, one pass of the encoder

## Constraints kept in this round

All new training uses only the case curves, the likelihood of the SIR/neural decoder, and the priors of the latent variables. There is no supervision by true parameters, no numerical posterior as teacher, and no optimization at test time. Only β and α are inferred; ρ=0.10 and k=10 are known constants.

The hybrid decoder keeps both models: a neural network gives the correction of β(t) (strength 0.5, residual with 4 dimensions), and the SIR model then gives the mean of the cases. At test time the encoder takes the case curve and returns the whole approximate posterior at once; summarizing the distribution does not change the weights.

## Checks done

1. The means of the simulator and the pure SIR decoder, the negative binomial likelihood, the analytic KL, and the SIR gradients were checked; no clear error in a formula was found.
2. The original convolutional encoder and the full-sequence encoder used the same 8,000 training curves, 500 validation curves, and 160 epochs of the ordinary ELBO. The log-likelihood is averaged over several draws to reduce the gradient noise; this is not IWAE.
3. The first test showed better point estimates but intervals that are too narrow. That test set then became development data.
4. On the same training/validation sets, continued training of the Gaussian, the curved posterior, and the feature of cumulative cases were compared. The second batch of new tests still showed low coverage and became development data too.
5. Finally a two-component mixture posterior was tried. All candidates still use the original ELBO, without a posterior teacher. The mixture uses stratified reparameterized draws, with the expectation taken by the mixture weights.
6. The final confirmation uses held-out data that had never been used; only these results are quoted below.

## Final choice and separation

Training seed 7101, validation seed 7102. Final held-out set: seed 11103, 1,000 curves.
The validation ELBO is compared first (five fixed random streams, 32 likelihood evaluations in total per curve) and the choice is recorded; only then are the final test data generated.
The numerical grid is computed only after the encoder predictions are done and serves only as a scoring reference.

'''
md+=f"Version chosen on the validation set: **{labels[chosen]}**, weights in `{sel['checkpoint']}`.\n\n| Candidate | Mean validation negative ELBO (smaller is better) |\n|---|---:|\n"
for n,v in sel['scores'].items():md+=f"| {labels[n]} | {v['mean_validation_elbo']:.5f} |\n"
md+='\n## α: the same final held-out curves\n\n| Method | Correlation | RMSE | Bias | 90% coverage |\n|---|---:|---:|---:|---:|\n'
for n in ['cnn','gaussian','curved','mixture']:
 a=r['models'][n]['metrics']['alpha'];md+=f"| {labels[n]}{' (chosen by validation)' if n==chosen else ''} | {a['corr']:.3f} | {a['rmse']:.4f} | {a['bias']:+.4f} | {a['cover90']:.1%} |\n"
a=grid['metrics']['alpha'];md+=f"| Pure SIR, numerical reference | {a['corr']:.3f} | {a['rmse']:.4f} | {a['bias']:+.4f} | {a['cover90']:.1%} |\n"
md+='\n## All metrics of the hybrid chosen by validation\n\n| Parameter | Correlation | RMSE | Bias | 90% coverage |\n|---|---:|---:|---:|---:|\n'
for n,a in r['models'][chosen]['metrics'].items():md+=f"| {n} | {a['corr']:.3f} | {a['rmse']:.4f} | {a['bias']:+.4f} | {a['cover90']:.1%} |\n"
md+='''
## How to understand whether it is completely fixed

Point estimates and uncertainty are two separate problems. A higher correlation does not mean an accurate posterior. RMSE, bias, and interval coverage have to be looked at together; as long as the nominal 90% coverage is not reached, the problem stays open.

This round bought no results with reference answers or curve-by-curve optimization, and it did not pick the better candidate by the test results. The numerical reference itself has an error, and no estimate can be expected to equal the truth for every noisy curve.

The following conclusions cannot be drawn from this round:

- That all errors of the original three-parameter Colab come from one bug in the code; no such single error was found.
- That the new network structure alone explains the improvement; the inputs, the initialization, the number of draws, and the training budget changed too.
- That results with known fixed ρ and k carry over directly to an unknown reporting factor or real epidemics.
- That the pure SIR grid is the exact posterior of the complete hybrid; it has no neural residual.
- That this round shows robustness to interventions/misspecification; the final version has not been tested in these situations.

This round was a development in several stages, started from known failures. The first two test batches became development records; only the third held-out set is the final confirmation here. If the method is adjusted again because of it, other held-out data are needed.

## Entry points and files

- `infer_elbo_only.py`: single entry point for inference with one pass of the encoder; supports Gaussian, curved, and mixture posteriors.
- `train_elbo_only.py`: first stage, ELBO of the observed data.
- `train_curved_elbo.py`: comparison of posterior shapes and a control with the same budget.
- `train_mixture_elbo.py`: ordinary ELBO with the two-component posterior.
- `evaluate_mixture_confirm.py`: choice by validation and scores on the final held-out set.
- `tests/check_elbo_only.py`, `tests/check_curved_elbo.py`, `tests/check_mixture_elbo.py`: tests of the formulas, the gradients, the distributions, and the single-pass inference.
- `results_elbo/final_holdout/selection.json`: choice made before the test.
- `results_elbo/final_holdout/evaluation.json`: complete final metrics.

'''
md+=f"Example of inference (input: .npy array with 120 days of non-negative case counts):\n\n```bash\n/opt/anaconda3/envs/epidemic/bin/python infer_elbo_only.py cases.npy --checkpoint {sel['checkpoint']}\n```\n"
md+='''
For the complete training and the choices at each stage, see `results_elbo/PROTOCOL.md`. The model weights, logs, and final predictions are kept.
The original Colab baseline was not overwritten; the attempts with a posterior teacher and with curve-by-curve optimization are not part of the current approach. This round had not been pushed to GitHub at the time.

![Alpha final comparison](alpha_final.png)
'''
a=r['models'][chosen]['metrics']['alpha'];g=grid['metrics']['alpha']
conclusion=f"## Conclusion\n\nCurrent α correlation {a['corr']:.3f}, RMSE {a['rmse']:.4f}, 90% interval coverage {a['cover90']:.1%}; the pure SIR reference on the same data has {g['corr']:.3f}, {g['rmse']:.4f}, {g['cover90']:.1%}. The point estimates are close to the reference, but this does not show that the complete posterior is accurate or that the original three-parameter problem is completely solved.\n\n"
md=md.replace('## Constraints kept in this round',conclusion+'## Constraints kept in this round',1)
(p/'REPORT.md').write_text(md)
fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
b=np.load(p/'cnn.npz');c=np.load(p/(chosen+'.npz'));g=np.load(p/'grid_mean.npy');truth=b['truth'][:,1]
series=[b['mean'][:,1],c['mean'][:,1],g[:,1]]
lo=min(truth.min(),*(x.min() for x in series));hi=max(truth.max(),*(x.max() for x in series))
for ax,x,title in zip(axes,series,['Original CNN + Hybrid','Validation-selected Hybrid','Constant-SIR reference']):
 ax.scatter(truth,x,s=9,alpha=.45,color='#237a88',edgecolors='none');ax.plot([lo,hi],[lo,hi],'--',color='#888')
 ax.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='True alpha (per day)',ylabel='Posterior mean alpha (per day)');ax.set_aspect('equal')
 ax.set_title(title+f'\nr = {np.corrcoef(x,truth)[0,1]:.3f}',fontsize=10)
fig.suptitle('Final untouched holdout: 1,000 outbreaks\nOrdinary ELBO, no parameter labels or posterior teachers; one encoder pass',fontsize=12)
fig.savefig(p/'alpha_final.png',dpi=150);plt.close(fig)
print(p/'REPORT.md')

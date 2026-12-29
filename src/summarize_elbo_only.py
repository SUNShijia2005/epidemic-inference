"""Summarize observation-only ELBO results after frozen test evaluation."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

p=Path('results_elbo/final');r=json.loads((p/'evaluation.json').read_text())
grid=r['constant_sir_grid'][-1]
labels={'cnn_control':'Original convolutional encoder + Hybrid','hybrid':'Full-sequence encoder + Hybrid','matched':'Full-sequence encoder + pure SIR','hybrid_seed17':'Full-sequence encoder + Hybrid (training seed 17)'}
md='''# Back to the original training principle: ELBO experiment with observed data only

## Principles kept in this round

Training uses only the case curves, the likelihood of the SIR/neural decoder, and the priors of the latent variables. There is no supervision by true parameters, no guidance by grid posteriors, and no curve-by-curve optimization after training. The final prediction comes from one encoder call; means and intervals then follow directly from the lognormal formulas, without draws.

Only β and α are inferred, with known ρ=0.10, k=10. The neural network of the hybrid first corrects β(t), which then enters the SIR model; the residual with 4 dimensions and the correction strength 0.5 are kept. The pure SIR is the strict comparison under the same model.

## What was changed and why

- The full-sequence encoder keeps the positions of all 120 days; its input contains log1p(y) and sqrt(y), standardized at each time point with statistics of the training set.
- The encoder returns a full-covariance Gaussian; the initial standard deviation of the physical posterior is exp(-1.5), so training does not start from a very wide, random predictive distribution.
- The ordinary ELBO averages the log-likelihood over 4 antithetic random draws, which reduces the gradient noise; the KL weight is 1, and it was not changed to IWAE.
- Learning rate 0.001, cosine decay, batch 128, 160 epochs. Every 5 epochs and after the last one, the validation ELBO is computed with 16 draws from fixed random numbers, and the model is saved by the validation loss.
- The original convolutional encoder serves as a control run at the same time, with the same data, number of epochs, optimizer, and ELBO with 4 draws.

The encoder, the input processing, and the initialization are compared as one set of changes. This experiment cannot show that a single component is the only cause.

## Separation of the data

Training 8,000 curves (seed 7101); validation 500 (seed 7102); final test 1,000 (seed 9103). The labels of the generating parameters are discarded in training. The test set is evaluated only after training and the choice of the weights are finished; the posterior grid is a scoring reference computed only after the encoder output.

## Final results for α on the same test curves

| Method | Correlation | RMSE | Bias | 90% interval coverage |
|---|---:|---:|---:|---:|
'''
for key in ['cnn_control','hybrid','matched','hybrid_seed17']:
 m=r['models'][key]['metrics']['alpha']
 md+=f"| {labels[key]} | {m['corr']:.3f} | {m['rmse']:.4f} | {m['bias']:+.4f} | {m['cover90']:.1%} |\n"
m=grid['metrics']['alpha'];md+=f"| Pure SIR, numerical reference | {m['corr']:.3f} | {m['rmse']:.4f} | {m['bias']:+.4f} | {m['cover90']:.1%} |\n"
md+='''
The numerical reference has no neural residual and is not the exact posterior of the hybrid. It is used here only to measure the inference error of the pure SIR control and to show how much recovery the data allow when ρ and k are known.

## β and R₀ checked as well

| Method | Parameter | Correlation | RMSE | Bias | 90% interval coverage |
|---|---|---:|---:|---:|---:|
'''
for key in ['cnn_control','hybrid','matched','hybrid_seed17']:
 for par in ['beta','R0']:
  m=r['models'][key]['metrics'][par]
  md+=f"| {labels[key]} | {par} | {m['corr']:.3f} | {m['rmse']:.4f} | {m['bias']:+.4f} | {m['cover90']:.1%} |\n"
md+='\n## Joint posterior and calibration of the α intervals\n\n'
for key in ['cnn_control','hybrid','matched','hybrid_seed17']:
 a=r['models'][key]
 md+=f"- {labels[key]}: coverage of the joint 90% region of β/α {a['joint_beta_alpha_cover90']:.1%}; actual coverage of α by nominal level {a['alpha_calibration']}.\n"
md+='\n## Choice by validation and neural correction\n\n'
for key in ['cnn_control','hybrid','matched','hybrid_seed17']:
 a=r['models'][key];ck=a['checkpoint']
 md+=f"- {labels[key]}: epoch {ck['selected_epoch']} chosen, validation negative ELBO={ck['val_loss']:.4f}; mean absolute correction of log β on the test curves={a['mean_abs_log_beta_correction']:.5f}.\n"
md+='''
## How to read the evidence

There is no training on reference answers and no optimization at test time. The results should be judged by the error of the means together with the coverage, not by the correlation alone.
With known fixed ρ and k the task differs from the original three-parameter Colab, so this round cannot be said to explain all errors of the original experiment.
Hybrid training was repeated with seed 17, and both results are reported; misspecification, an unknown reporting factor, and real epidemics still need their own experiments.
If the coverage clearly deviates from 90%, the problem stays marked as unsolved even when the correlation improves.

Checks passed: the means of the simulator and the pure SIR decoder agree, the KL agrees with the PyTorch distributions, the multi-sample objective is indeed the ordinary ELBO, the SIR derivatives agree with finite differences, and inference calls the encoder only once and does not change the weights.

## Stability of the numerical reference

'''
for g in r['constant_sir_grid']:
 md+=f"- {g['size']}×{g['size']}, range ±{g['span']}: largest posterior mass at the boundary {g['max_boundary_mass']:.3g}"
 if 'max_mean_change' in g:md+=f"; largest change of a mean relative to the previous grid {g['max_mean_change']:.3g}"
 md+='.\n'
md+='''
## Reproduce

```bash
/opt/anaconda3/envs/epidemic/bin/python train_elbo_only.py --scale 0 --out results_elbo/matched
/opt/anaconda3/envs/epidemic/bin/python train_elbo_only.py --scale 0.5 --out results_elbo/hybrid
/opt/anaconda3/envs/epidemic/bin/python train_elbo_only.py --encoder cnn --scale 0.5 --out results_elbo/cnn_control
/opt/anaconda3/envs/epidemic/bin/python evaluate_elbo_only.py
/opt/anaconda3/envs/epidemic/bin/python summarize_elbo_only.py
```

The complete metrics, with the configuration and weight hash of each model, are in evaluation.json. The models, the training logs, and the data of the figures are kept too.
If the method is changed because of these test data, new held-out data are needed for the evaluation. The old Colab and the uploaded baseline are kept; this round had not been pushed to GitHub at the time.

![Alpha comparison](alpha_comparison.png)
'''
(p/'REPORT.md').write_text(md)
fig,axes=plt.subplots(2,2,figsize=(9,8),layout='constrained')
series=[]
for key in ['cnn_control','hybrid','matched']:
 d=np.load(p/(key+'.npz'));series.append((d['truth'][:,1],d['mean'][:,1]))
series.append((series[0][0],np.load(p/'grid_mean.npy')[:,1]))
lo=min(min(x.min(),y.min()) for x,y in series);hi=max(max(x.max(),y.max()) for x,y in series)
titles=['Original CNN + Hybrid','Full-sequence MLP + Hybrid','Full-sequence MLP + SIR','Constant-SIR grid reference']
for ax,(x,y),title in zip(axes.flat,series,titles):
 ax.scatter(x,y,s=9,alpha=.45,color='#257a8d',edgecolors='none');ax.plot([lo,hi],[lo,hi],'--',color='#999')
 ax.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='True alpha (per day)',ylabel='Posterior mean alpha (per day)')
 ax.set_aspect('equal');ax.set_title(title+f'\nr = {np.corrcoef(x,y)[0,1]:.3f}',fontsize=10)
fig.suptitle('Observation-only ELBO; one-pass encoder predictions\nSame 1,000 held-out outbreaks, known reporting multiplier and dispersion',fontsize=12)
fig.savefig(p/'alpha_comparison.png',dpi=150);plt.close(fig)
print(p/'REPORT.md')

"""Build the alpha diagnostic figure and report from saved experimental results."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch

P=Path('results_alpha')
def read(name):return json.loads((P/name).read_text())
base=read('diagnostic.json')
matched=read('refined_long.json')
hybrid=read('refined_hybrid_long.json')
validation=read('refined_validation.json')
grid=(base.get('grid_validation') or base['grid'])[-1]

def row(label,metric):
 return f"| {label} | {metric['corr']:.3f} | {metric['rmse']:.4f} | {metric['bias']:+.4f} | {metric['cover90']:.1%} |"

md='''# α recovery: comparison under the same model and optimization of the posterior

## Design

This is a new two-parameter diagnosis, not a new run of the two earlier Colabs.
Only β and α are inferred; ρ is known and fixed at 0.10, k is known and fixed at 10. The simulator and the pure SIR decoder share the same SIR function, priors, and negative binomial observation model. Population 100,000, 20 initial infections, 120 observed days.

Training 2,000, validation 300, and test 200 simulated curves; 60 epochs of the ordinary ELBO. Pure SIR and hybrid use the same data split. The hybrid keeps the neural correction of β(t) (strength 0.5, residual with 4 dimensions), so it is not a strict comparison under the same model.

Optimization of the posterior: the Gaussian posterior parameters of each curve start from the encoder output and are updated with the same ELBO; all model weights are frozen. It uses 32 Monte Carlo draws and 1,200 steps. For the hybrid, the residual posterior is optimized as well. The true parameters never enter the optimization and serve only for the final evaluation.

## α: results on the same test curves

| Method | Correlation | RMSE | Bias | 90% interval coverage |
|---|---:|---:|---:|---:|
'''
md+='\n'.join([row('Pure SIR: direct encoder output',matched['before']['alpha']),row('Pure SIR: posterior optimized curve by curve',matched['after']['alpha']),row('Pure SIR: numerical reference on a grid',grid['metrics']['alpha']),row('Hybrid: direct encoder output',hybrid['before']['alpha']),row('Hybrid: posterior optimized curve by curve',hybrid['after']['alpha'])])
md+='''

The grid uses the constant SIR, so it is not a complete posterior reference for the hybrid. The same number of steps does not mean that the two models have converged to the same degree.

## Independent evaluation data

The existing pure SIR model and the setting of 1,200 steps stay fixed; another 200 curves are generated with the new seed 202, without retraining. These data are not used to choose the model or the number of steps.

| Method | Correlation | RMSE | Bias | 90% interval coverage |
|---|---:|---:|---:|---:|
'''
md+='\n'.join([row('encoder direct output',validation['before']['alpha']),row('posterior optimized curve by curve',validation['after']['alpha'])])
md+='''

## Check of the numerical reference

The grid starts at 201×201 with a range of ±4 prior standard deviations and is refined and extended step by step to 901×901 with a range of ±6.
'''
md+=f"The largest posterior mass at the final boundary is {grid['max_boundary_mass']:.2g}; relative to the previous grid, the largest absolute change of the posterior means of β, α, R₀ is {grid['max_mean_change']:.2g}. The complete check is saved in diagnostic.json.\n"
md+='''
## Conclusions and limitations

- The encoder from this small training run does not approximate the posterior under the same model well enough. With the generative model unchanged, optimizing the posterior alone clearly improves the recovery of α, which shows that the approximation error of the inference is an important source of error in this experiment.
- The same model does not mean that the posterior mean of every noisy curve equals the truth; the grid reference still has an error. Its correlation is not a theoretical upper limit.
- Fixed ρ and k are additional known information, so the conclusions cannot be applied directly to the original three-parameter Colab, and they do not prove that the unknown ρ causes all of the earlier errors.
- Curve-by-curve optimization makes inference more expensive; this improvement must not be described as the performance of a single pass of the encoder. How to bring the encoder itself closer to this posterior still needs work.
- This is a small diagnosis with a single training seed; the check on independent data does not replace repeated independent training. The coverage is estimated from 200 curves and still has sampling variation.
- A model should not pass on its correlation alone; RMSE, bias, coverage, and the shape of the posterior have to be checked as well.

## Files and reproduction

```bash
/opt/anaconda3/envs/epidemic/bin/python experiment_alpha.py
/opt/anaconda3/envs/epidemic/bin/python refine_alpha.py --steps 1200 --out results_alpha/refined_long
/opt/anaconda3/envs/epidemic/bin/python refine_alpha.py --checkpoint results_alpha/diagnostic_hybrid.pt --steps 1200 --out results_alpha/refined_hybrid_long
/opt/anaconda3/envs/epidemic/bin/python refine_alpha.py --eval_seed 202 --steps 1200 --out results_alpha/refined_validation
/opt/anaconda3/envs/epidemic/bin/python summarize_alpha.py
```

The models, evaluation samples, and metrics of each group are saved in results_alpha/. Early trials with 400/600 steps are kept too and must not be mixed with the 1,200-step results above. The code aligned with the original Colab and the notebook stay unchanged. This round was not pushed to GitHub at the time.

![Alpha recovery](alpha_recovery.png)
'''
(P/'REPORT.md').write_text(md)
# Three visual comparisons under exactly the same matched model/data.
before=np.load(P/'diagnostic_matched_evaluation.npz')
after=np.load(P/'refined_long_evaluation.npz')
gridpath=P/'grid_reference.pt'
if not gridpath.exists():gridpath=P/'diagnostic_grid_reference.pt'
gm=torch.load(gridpath,map_location='cpu',weights_only=False)['mean'].numpy()
truth=before['truth'][:,1]
estimates=[before['draws'][:,:,1].mean(0),after['draws'][:,:,1].mean(0),gm[:,1]]
labels=['Encoder only','Encoder + posterior refinement','Numerical posterior reference']
fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
lo=min(truth.min(),*(e.min() for e in estimates))-.005
hi=max(truth.max(),*(e.max() for e in estimates))+.005
for ax,est,label in zip(axes,estimates,labels):
 ax.scatter(truth,est,s=15,alpha=.65,color='#287c8e',edgecolors='none')
 ax.plot([lo,hi],[lo,hi],'--',color='#888',lw=1)
 ax.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='True alpha (per day)',ylabel='Posterior mean alpha (per day)')
 ax.set_aspect('equal');ax.set_title(label+'\n'+f'r = {np.corrcoef(truth,est)[0,1]:.3f}',fontsize=10)
fig.suptitle('Same SIR model, same 200 outbreaks; known reporting multiplier and dispersion',fontsize=12)
fig.savefig(P/'alpha_recovery.png',dpi=160);plt.close(fig)
print(P/'REPORT.md')

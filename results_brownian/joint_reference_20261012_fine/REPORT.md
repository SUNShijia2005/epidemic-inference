# β(t) and unknown α: diagnosis under the same model (2026-10-12)

This report asks why α is estimated poorly in the current Brownian β(t) model. A comparison with constant β cannot answer that question. The production VAE weights are unchanged, and this is not a performance report of a new model.

## Main findings

1. **The current VAE has a measurable inference error.** On 32 outbreaks fixed in advance, 30 of the 90% intervals of α are narrower than the numerical reference under the same model; the median width ratio is 0.887, about 11.3% narrower. The root-mean-square deviation of the log α center is 0.528 reference posterior standard deviations. The median ratio of the daily interval widths of β is 0.917.
2. **The center can still be improved with the case data alone.** With the posterior covariance and the quadratic transformation unchanged, only the center was optimized for 750 steps per outbreak; for all 32 outbreaks the ELBO improves by more than twice the paired Monte Carlo standard error. The error of the center falls from 0.528 to 0.325 reference standard deviations, 38.4% less. This supports that the encoder output can be optimized further, but it does not prove that this explains the whole error or that the single-pass VAE has been fixed. No true parameters were read for this diagnosis; the fits were saved first and the reference draws were read afterwards for the comparison.
3. **The data also constrain α only to a limited degree.** In the numerical reference, the median ratio of posterior to prior standard deviation of log α is 0.783; the median absolute posterior correlation between log β and log α is 0.724. This shows a clear joint uncertainty of the two, but it does not directly prove structural non-identifiability, let alone that α can never be estimated well.
4. **So far there is no evidence for giving α a more complex univariate distribution first.** The median absolute skewness of log α in the reference is only 0.047. The first target should be the map from the cases to the joint posterior center and the joint β–α correlation, improved with the counts-only ELBO; this skewness alone does not rule out problems in the tails or in the shape of the joint distribution.

## How the reference was made and whether it is reliable

- Exactly the same 121-dimensional prior, 120-day Brownian log β, unknown constant α, discrete SIR solution with two substeps, and negative binomial case model.
- Simulation seed 520001; all 32 outbreaks fixed in advance, with no selection of easy or good-looking ones.
- 4 chains per outbreak, each with 1500 warmup and 3000 saved draws.
- The frozen VAE only provides a fixed, invertible linear preconditioner; the sampling target is still the original likelihood of the cases times the prior, and the VAE posterior density does not enter. The chains start without reading the true values.
- Checked: all 121 latent variables, log β on 120 days, log(β/α) on 120 days, and the log posterior.
- The worst rank/folded split R-hat is 1.004581, the smallest bulk ESS 3261, the smallest tail ESS 4941; there were no divergences among the kept draws, and all outbreaks pass the limits set in advance.
- The first reference, with a larger step size, had divergences and was not used for any conclusion; its failed results are in the neighboring folder `joint_reference_20261012`. This run lowered the step size to a quarter and raised the number of leapfrog steps; the limits were not relaxed.
- Convergence checks are numerical evidence, not an analytic guarantee of exactness.

## 32 outbreaks: complete evaluation (not a new benchmark of overall coverage)

|Metric|Frozen VAE|Numerical reference under the same model|
|---|---:|---:|
|α RMSE|0.04280|0.03770|
|α 90% interval coverage|26/32 = 81.25%|25/32 = 78.125%|
|α mean interval width|0.08993|0.10129|
|β RMSE|0.16938|0.15856|
|β daily 90% interval coverage|81.72%|90.23%|

The α coverage of the reference is not better, and this result must be kept; the reference method cannot be called better on every metric. 32 independent epidemics are too few for a stable estimate of overall coverage, and the 120 days of one epidemic do not count as 120 independent ones. The direct evidence that locates the problem here is **the difference in posterior center and width for the same outbreak**, not a guarantee derived from coverage in a small sample.

## Bugs and numerical issues: limits

The existing independent checks of the likelihood, the gradients, the curvature transformation, and the prediction found no bug in a formula that could explain the present deviation under the same model. The missing check for invalid input in the native interface was fixed, but normal earlier inputs never triggered it. Euler with two substeps has an integration error relative to an accurate continuous SIR solution, see the previous check of the code; the VAE and the reference use the same discrete model here, so the gap between them cannot be attributed to different solvers. The integration accuracy still has to be dealt with separately before any real application.

## Concrete goals for the next change

Keep the generative model and the priors; first improve the joint posterior center and the correlation structure returned by the encoder, with training and validation by the ordinary ELBO on newly simulated cases. One option is to unfreeze the encoder layers that were frozen so far, train them jointly, and compare fairly with a baseline that trains only the new heads. Local optimization for each outbreak is for diagnosis only; if it becomes part of the prediction, this must be stated as inference with optimization and no longer advertised as single-pass prediction. Reference draws and true values must not enter the training objective or any interval calibration. After the model has been chosen, report the RMSE, coverage, and interval width of α and β on a new and sufficiently large test set.

## Output and reproduction

- `comparison.json`: all summaries and the results for each outbreak.
- `convergence.json`: convergence checks for all outbreaks.
- `counts_only_local_center.json`: diagnosis by local optimization on the observed data.
- `alpha_posterior_comparison.png`: comparison of the α posteriors for the first 3 outbreaks, fixed in advance.
- `width_and_center.png`: deviations of interval width and center for all 32 outbreaks.
- From the root run `python src/joint_brownian_reference.py --out <new_folder> --step-scale 0.25`; once the reference has passed, run `python src/compare_joint_brownian_reference.py --root <new_folder>`.
- Local diagnosis of this round: `python src/diagnose_joint_reference_centers.py` (uses the existing outbreaks in this folder; does not change the production model).

Production checkpoint SHA256: `07c31fc6606c4a8cc264dcd2fe501e8994679cc44129d42b0b2f730e12276bf2`.

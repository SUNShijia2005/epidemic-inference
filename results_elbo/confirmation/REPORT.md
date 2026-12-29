# Final confirmation with the ELBO only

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

Chosen: `curved_hybrid`. The choice uses the validation ELBO only; it was recorded before the final test curves were generated.

| Candidate | Validation negative ELBO (smaller is better) | Additional epochs |
|---|---:|---:|
| curved_hybrid | 349.47459 | 81 |
| continued_gaussian | 349.50817 | 100 |
| cumulative_gaussian | 349.50338 | 100 |

## Results for α on new held-out data

Training 8,000 curves (7101), validation 500 (7102); final confirmation 1,000 (10103), with another seed than the test of the first stage.
First stage 160 epochs; the candidates of the second stage continue for 100 epochs each, and the weights are kept by the validation loss. The second stage estimates the ELBO with 8 antithetic random draws per curve; validation uses 32 draws.

| Method | Correlation | RMSE | Bias | 90% interval coverage |
|---|---:|---:|---:|---:|
| First stage, Gaussian Hybrid | 0.868 | 0.0211 | +0.0006 | 84.4% |
| Validation-selected Hybrid | 0.869 | 0.0210 | +0.0008 | 86.3% |
| Curved posterior + pure SIR | 0.869 | 0.0211 | +0.0008 | 87.4% |
| Pure SIR, grid reference | 0.879 | 0.0203 | +0.0010 | 88.8% |

## All metrics of the chosen hybrid

| Parameter | Correlation | RMSE | Bias | 90% coverage |
|---|---:|---:|---:|---:|
| beta | 0.979 | 0.0184 | +0.0011 | 86.3% |
| alpha | 0.869 | 0.0210 | +0.0008 | 86.3% |
| R0 | 0.973 | 0.1382 | -0.0053 | 85.9% |

β/α joint 90% region, coverage: 85.7%.

## What should not be overinterpreted

- An approximate posterior is not the exact posterior. A higher correlation with insufficient coverage is not a complete solution.
- With known fixed ρ and k, this round does not carry over directly to the original three-parameter Colab, an unknown reporting factor, or real epidemics.
- The numerical grid has no neural residual; it is a reference for the pure SIR only, not the complete posterior of the hybrid.
- The comparison of the first stage changes the encoder, the inputs, and the initialization at once; the improvement cannot be attributed to one of them.
- Another randomly initialized hybrid of the first stage is recorded in `results_elbo/final/`; the final candidate of the second stage has not been repeated with several training seeds.
- This round has no tests with interventions/misspecification, so it cannot be claimed that the neural network handles deviations in real data robustly.

## Stability of the numerical reference

- 501×501, range ±5.0, largest boundary mass 8.46e-05.
- 751×751, range ±6.0, largest boundary mass 4.02e-08, largest change of a mean relative to the previous grid 0.000337.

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

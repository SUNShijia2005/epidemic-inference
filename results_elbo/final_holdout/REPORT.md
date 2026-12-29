# α recovery: observed data only, ordinary ELBO, one pass of the encoder

## Conclusion

Not completely solved. On 1,000 completely new curves, the hybrid chosen by validation has a correlation of 0.881 and an RMSE of 0.0192 for α, close to the 0.893 and 0.0183 of the numerical reference for the pure SIR; but the nominal 90% intervals cover 86.9%, still too little.
On the same data the coverage of the numerical reference is 88.5%, with variation from the finite sample as well. Being close to the reference does not mean that the complete posterior is accurate or that the original three-parameter problem is solved.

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

Version chosen on the validation set: **Full-sequence encoder + curved posterior**, weights in `results_elbo/curved_hybrid/model.pt`.

| Candidate | Mean validation negative ELBO (smaller is better) |
|---|---:|
| Full-sequence encoder + curved posterior | 349.46507 |
| Full-sequence encoder + two-component posterior | 349.46761 |

## α: the same final held-out curves

| Method | Correlation | RMSE | Bias | 90% coverage |
|---|---:|---:|---:|---:|
| Original convolutional encoder + Hybrid | 0.874 | 0.0197 | +0.0011 | 83.5% |
| Full-sequence encoder + Gaussian posterior | 0.879 | 0.0193 | +0.0006 | 85.4% |
| Full-sequence encoder + curved posterior (chosen by validation) | 0.881 | 0.0192 | +0.0007 | 86.9% |
| Full-sequence encoder + two-component posterior | 0.881 | 0.0192 | +0.0006 | 87.4% |
| Pure SIR, numerical reference | 0.893 | 0.0183 | +0.0010 | 88.5% |

## All metrics of the hybrid chosen by validation

| Parameter | Correlation | RMSE | Bias | 90% coverage |
|---|---:|---:|---:|---:|
| beta | 0.981 | 0.0167 | +0.0010 | 87.0% |
| alpha | 0.881 | 0.0192 | +0.0007 | 86.9% |
| R0 | 0.977 | 0.1239 | -0.0022 | 85.7% |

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

Example of inference (input: .npy array with 120 days of non-negative case counts):

```bash
/opt/anaconda3/envs/epidemic/bin/python infer_elbo_only.py cases.npy --checkpoint results_elbo/curved_hybrid/model.pt
```

For the complete training and the choices at each stage, see `results_elbo/PROTOCOL.md`. The model weights, logs, and final predictions are kept.
The original Colab baseline was not overwritten; the attempts with a posterior teacher and with curve-by-curve optimization are not part of the current approach. This round had not been pushed to GitHub at the time.

![Alpha final comparison](alpha_final.png)

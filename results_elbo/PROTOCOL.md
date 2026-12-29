# Checks of the ELBO with observed data only

## Fixed constraints

- Only β and α are estimated; ρ=0.10 and k=10 are known constants. The pure SIR is the strict comparison under the same model; the hybrid adds a neural correction of β(t).
- Training and model choice use only the case curves, the standard normal prior, and the ELBO; labels of the generating parameters, numerical posteriors, or optimized posteriors are never used as targets.
- Training seed 7101 (8,000 curves), validation seed 7102 (500 curves). Every configuration runs for 160 epochs, and the weights are saved by the validation ELBO only.
- The final test seed 9103 (1,000 curves) is evaluated after the configuration and the weights are fixed. At test time only the encoder runs and posterior draws are taken; no parameters are updated.
- The grid is used only for comparison after the final encoder predictions are done, and it represents only the pure SIR model without the neural correction.

## Comparisons fixed in advance for this round

1. MLP encoder that keeps the complete time series + pure SIR.
2. The same MLP encoder + hybrid decoder.
3. The original convolutional encoder + hybrid decoder, with the same amount of training data, number of epochs, and multi-sample ELBO.

The improved versions use log1p and square-root features of the cases, standardization with the training set at each time point, and a more moderate initial posterior variance.
The multi-sample objective is the mean log likelihood plus the analytic KL, always with weight 1; it is neither IWAE nor supervision by posteriors.
Antithetic pairs of random draws only reduce the Monte Carlo noise and do not change the expected training objective.

CNN against MLP compares encoder, features, and initialization as a whole and does not show which component makes the difference.
Results with fixed ρ and k cannot be attributed directly to one particular error of the original three-parameter Colab.

## How to interpret the results

Correlation, RMSE, bias, and 90% interval coverage are all reported for β, α, R0. The pure SIR is compared with the numerical reference;
Hybrid results are checked mainly for additional bias or intervals that are too narrow. A higher correlation alone does not mean that the problem is solved.
If the method is adjusted further because of this final test, the test becomes development data and another batch of new data is needed for the final evaluation.

Before the final test set was evaluated, a second hybrid training seed 17 was added, with the same configuration and data,
to check the randomness of the training. The results of both seeds are reported; the better one is not picked by its test results.

## Second stage (after the first tests showed intervals that are too narrow)

From now on the first data with seed 9103 serve only as a development record and no longer as independent final evidence.
Further comparisons on the original training/validation data:

- keep the hybrid decoder and add a curved two-dimensional posterior;
- the same training budget but with the curvature fixed at zero (ordinary Gaussian control);
- ordinary Gaussian with an extra feature, the cumulative cases computed from the observed cases.

All these versions use the original ELBO, 8 antithetic draws, and 100 more epochs; validation uses the ELBO with 32 draws.
Cumulative cases are not a parameter label, and the statistics of all new features still come from the training set only.
The 1,000 curves with the new seed 10103 are generated only after the hybrid version has been chosen by the validation ELBO.
No new model may use numerical posteriors or true parameters as training targets.
A pure SIR model is also trained with the curved posterior to check whether the problem belongs to the neural residual alone.

## Third stage: check of a mixture posterior

The second test batch (10103) showed that the curved posterior still covers too little, so it too became a development record.
Finally a two-component Gaussian mixture posterior is compared with the curved posterior, still optimizing only the ELBO of the observed data.
The two components use stratified reparameterized draws, and the expectation is taken with the mixture weights; the training objective has no posterior teacher.
The training and validation sets are the same; the choice uses the mean validation ELBO over five fixed random streams, and both models use
32 likelihood draws in total per curve. The 1,000 final held-out curves with seed 11103 are generated only after the choice has been recorded.
All models are reported in the end; the test results are not used to pick the better one.

## Fourth stage: first a diagnosis of center/width, then a comparison with new training data

Seed 11103 has now been used for diagnosis and becomes development data; it can no longer be called an unused final held-out set.
With frozen weights, the ordinary Gaussian and the curved posterior are compared with the grid reference of the pure SIR model. For the curved posterior, the median ratio of the α
interval widths is 0.996, while the center still has an error; the low coverage is therefore not simply put down to intervals that are too narrow.
Replacing centers/intervals by those of the grid serves only to split the error; it never enters training, model choice, or actual inference.

This round tests only one factor, the repeated use of the training data:

- start from the existing weights of the curved pure SIR and of the hybrid, with two branches each, fixed and fresh.
- fixed uses the 8,000 curves of seed 7101 again; fresh uses 8,000 newly simulated curves in every epoch,
  generated with seeds 20000–20059 for epochs 0–59. Both take only the observations, not the parameter labels.
- All four branches train for 60 epochs with the same number of batches, the ordinary ELBO with 8 draws, and the same learning-rate schedule;
  training seed 127, with the standardization of the original training set. The random numbers of the simulator and of the training are separate.
- Weights are saved only by the ELBO of the observations on the original validation set 7102; the weights from before training are a candidate too.
- Finally, five fixed random streams (8801–8805) with 32 likelihood draws each compare the validation ELBO of the old hybrid, the
  fixed Hybrid, and the fresh hybrid; the new test data are generated only after the choice has been recorded.
- The new test is planned with seed 12103 and 2,000 curves. All branches are reported in full; the choice must not be changed because of the test results.
- If fresh brings no clear improvement, the negative result is reported honestly and the default entry point for inference stays as it is.

## Fifth stage: less sampling noise in training

First, with the fresh hybrid of the previous round frozen, the first two batches of the original training set and 64 random streams are used to measure, for 8 and
32 draws, the noise of the ELBO and of the gradient in the output layer for the mean of α; no true parameters or reference posteriors are used.
If the noise really falls, the following planned comparison is run:

- two branches start from `fresh_ablation/hybrid_fresh/model.pt` with the same structure, standardization,
  ordinary ELBO, and learning-rate schedule; only the number of likelihood draws per curve changes (8 / 32).
- Both train for 40 epochs with 8,000 new observed curves each, seeds 30000–30039; the order of the batches is fixed separately with
  seeds 40000–40039. 32 draws need more computation, so this is not a comparison with equal computing budget.
- Training seed 227; weights are saved by the validation ELBO with 64 draws, and the weights from before training remain a candidate.
- Afterwards the original default hybrid, the fresh hybrid of the previous round, and the branches with 8/32 draws are compared on validation set
  7102 by the ELBO with five random streams 8901–8905 and 128 draws each, and the choice is recorded first.
- Only then are the 2,000 new test curves with seed 13103 generated. All candidates are reported together, and the choice is not changed because of the test.
- The old test seed 12103 serves as an earlier comparison; its labels must not be used in this round to train or choose a model.
- Actual inference is still one forward pass of the encoder, without parameter labels, a reference posterior as teacher, or curve-by-curve optimization.

# VAE encoder improvement: inference with one forward pass

The Brownian log β prior, the fixed values of the other physical parameters, the SIR decoder, the Gaussian posterior with rank-24 precision, and the ordinary ELBO are kept. New is a time-series encoder with dilated convolutions. It reads the level of the cases, changes between neighboring days, locally smoothed values, cumulative cases, the position in time, and the initial output of the old encoder, and it directly returns corrections of the path center and the precision factor. All additional inputs are computed from the cases or the fixed time grid, without extra observations.

The old weights serve as a frozen initial network; the new time-series network is trained with the ordinary ELBO. A prediction is one forward pass through a fixed computation graph: no SIR run, no optimization, no reading of MCMC results or true values, no calibrator. The C++ function used in training only speeds up the original SIR likelihood and gradient, was checked against PyTorch element by element, and does no sampling or teaching.

Comparison with the same budget: continued training of the original MLP and the new time-series network, 100 epochs each, with the same 2048 new case series per epoch, the same permutations and Monte Carlo streams, 16 draws, and batch size 64. The optimizer settings are the same; the number of parameters and the wall-clock time differ. The validation set of 512 series (130001) chooses the weights by the negative ELBO only and includes the original model. Validation scores: {'original': 326.72237396240234, 'continued_mlp': 325.20736503601074, 'temporal': 324.11327362060547}; selected: temporal. The 2048 new test curves (130003) were generated only afterwards, and the true β is used only for the evaluation.

|Model|β RMSE↓|Raw 90% interval coverage|Mean width|
|---|---:|---:|---:|
|original|0.13080|78.23%|0.17958|
|continued_mlp|0.12763|81.22%|0.18832|
|temporal|0.12127|84.14%|0.19376|

All results come from inference with one pass of the encoder, without calibration on true values, MCMC post-processing, or optimization for individual outbreaks. The figure always shows the first 6 test curves. The results rest on one training seed and simulations with the same mechanism and prove neither performance on real data nor an accurate posterior. For coverage by period, bootstrap intervals over curves, and batch inference times, see metrics.json.

## Previously used reference cases (diagnostic only)

Single-forward outputs compared against the old20-case MCMC set; this set is not a fresh generalization test and was not used for selection or supervision. No truth was read.

```json
{
  "original": {
    "reference_mass": 0.7366633333333333,
    "standardized_center_rms": 1.0038192766257592,
    "median_log_sd_ratio": 0.9600211692338256
  },
  "continued_mlp": {
    "reference_mass": 0.7867357291666667,
    "standardized_center_rms": 0.8399444048207498,
    "median_log_sd_ratio": 0.9703055492713533
  },
  "temporal": {
    "reference_mass": 0.8246505208333332,
    "standardized_center_rms": 0.4665341339842389,
    "median_log_sd_ratio": 0.9562930131879471
  }
}
```

## Deployment and checks

The default `predict-brownian` entry now loads `results_brownian/temporal/temporal/model.pt`, selected at epoch91 by validation ELBO. Existing historical checkpoints remain untouched. The default CLI was run on held-out input and its saved outputs match the evaluation outputs; only raw posterior mean and intervals are returned. Tests cover exact initial-model behavior, likelihood values/gradients, one forward pass, frozen backbone, and the portable PyTorch objective fallback.

The new encoder lowers fresh-test beta RMSE by about7.3% relative to the original, and improves uncalibrated coverage by5.91 percentage points. Equal-budget continued MLP training improves less. Batched CPU inference on2048 curves took about2.91seconds for temporal versus0.23seconds for the original; these are single-run measurements, not a controlled latency benchmark. The improvement has a computation cost and still falls short of90% coverage.

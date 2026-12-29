# Hybrid SIR VAE

The latest [three-seed stability check](results_brownian/joint_alpha_repeat/REPORT.md) reproduced the improvement on a new shared test set: alpha coverage79.44%–79.74%, beta83.14%–83.22%. This repeats the new training stage from a common warm start; it is not an end-to-end scratch replication. The default model is unchanged.

## Current Brownian model: curved joint posterior for unknown alpha and beta(t)

The default is `results_brownian/joint_iwae_20261013/wake/model.pt`, selected by counts-only validation before testing. It uses a reweighted wake encoder-training objective, retaining the same attention VAE, conditional posterior family, SIR decoder, priors and one-pass prediction. On 2048 fresh paired tests, alpha 90% coverage improves 81.05%→87.26%, beta pointwise coverage 84.32%→88.40%. Learned intervals widen, while interval scores improve by 6.5% and 2.8% respectively. Point-estimation RMSE is essentially unchanged and both intervals still under-cover 90%. No parameter labels, external posterior teacher, calibration, prediction-time weighting or local fitting. Same-budget ordinary continuation fails to improve; IWAE-DReG is retained as a separate unselected alternative. See the [current report](results_brownian/joint_iwae_20261013/REPORT.md). Earlier checkpoints remain available.

The current approach estimates β and α only, with known fixed ρ=0.10, k=10. Training uses case observations only, with reweighted wake updates of the encoder; a prediction runs the encoder once. The latest experimental candidate and the default model are kept separately.

## New: experiment with a random path β(t), without temperature

With α, ρ, k, the initial conditions, and the size of the fluctuations fixed, log β changes by daily Brownian increments and the posterior of the whole path is learned from the cases. Training uses the ordinary ELBO only; this is retrospective smoothing. See the [description of the experiment](results_brownian/README.md) and the [first results](results_brownian/pilot/REPORT.md). This is a separate experiment and does not replace the original model.

The second round compared continued training with new data in every epoch under the same budget, see the [diagnosis of the low coverage for Brownian β](results_brownian/continuation/REPORT.md). On the new test set the coverage rose from 70.13% to about 74%, still clearly below 90%.

## Start with these files

- **Second temperature experiment**: [curved posterior against a Gaussian control with the same budget](results_temperature/curved/evaluation/REPORT.md). On the same new tests, the interval coverage for β(t) rose from 79.99% with the model of the previous round to 83.88%, still below 90%; the extra gain in the point estimates is limited.
- **Improvement of the temperature experiment**: [old and new models on the same new test data](results_temperature/improvement/evaluation/REPORT.md). With newly simulated cases in every epoch, the RMSE of β(t) is about 2.8% lower, but the intervals still cover too little.
- **New temperature experiment**: [paths of β(t) and test results](results_temperature/evaluation/REPORT.md), assuming that the temperature is observed; simulation and decoding use the same temperature relation.
- **Figure of the parameter estimates**: [true and estimated β, α, R₀](results_elbo/sampling_ablation/evaluation/parameter_recovery.png)
- **Latest results**: [experiment report](results_elbo/sampling_ablation/evaluation/REPORT.md)
- **Comparison of the old and new versions**: a Word document in Chinese, not in this repository.
- **Full guide**: [model, training, and earlier results](docs/EXPERIMENT_GUIDE.md)

Latest test on 2,000 curves: for α, the candidate model has a correlation of 0.8846, an RMSE of 0.01896, and a 90% interval coverage of 88.75%. This is a two-parameter simulation with fixed ρ/k, so it cannot be compared on equal terms with the 0.616 of the original three-parameter Colab.

## Where the files are

| Location | Purpose |
|---|---|
| `run.py` | single entry point for common tasks |
| [src](src/) | code of the current model, training, evaluation, and figures |
| [results_elbo](results_elbo/) | models, metrics, figures, and synthetic data of the two-parameter experiments |
| [results_temperature](results_temperature/) | new control experiments with temperature-driven β(t) |
| [docs](docs/) | documents and detailed guide to the experiments |
| [notebooks](notebooks/) | earlier three-parameter Colab and its notes |
| [tests](tests/) | checks that the current model matches the Colab |
| [archive](archive/) | old projects, backups, and discontinued attempts |
| [results_hybrid](results_hybrid/) | earlier three-parameter results |

## Common tasks

Open a terminal in the project root and use a Python environment with PyTorch, NumPy, and Matplotlib.

```bash
# Scatter plots of the parameters for the latest candidate; reads saved results, no retraining
python run.py plot

# Inference with the current default model
python run.py predict counts.npy

# Inference with the latest experimental candidate
python run.py predict counts.npy --checkpoint results_elbo/sampling_ablation/mc32/model.pt

# Show the training options
python run.py train-base --help
```

`counts.npy` holds the case counts of 120 days, with shape `(120,)` or `(N, 120)`. Relative paths in the commands start from the project root.

Default weights: `results_elbo/curved_hybrid/model.pt`.
Latest candidate: `results_elbo/sampling_ablation/mc32/model.pt`.
These default weights of the two-parameter model stay unchanged; the temperature model below is a new experiment, trained separately.

## Experiment with temperature-driven β(t)

This separate control takes the cases and the observed temperature as input and estimates β0, α, and the temperature effect κ. It decodes with an explicit temperature formula and the SIR model, for now without the free neural residual of the original hybrid. It does not replace the old model.

On 1,000 new curves, the daily RMSE of β(t) is 0.04277 and the correlation for κ is 0.9377, but the daily 90% intervals of β(t) cover only about 77.52%, and the correlation for α is 0.7581. Part of the change over time can be recovered, but an accurate posterior cannot be claimed yet.

```bash
python run.py plot-temperature
python run.py predict-temperature observations.npz --output results_temperature/prediction.npz
```

The input file contains the two arrays `y` and `temperature`, both 120-day curves. For more, see the [description of the temperature experiment](results_temperature/README.md).

A separate comparison after continued training uses 2,000 new test curves: the RMSE of β(t) is 0.04541 for the original model and 0.04413 for the candidate trained on new data, with 90% coverage of 79.48% and 80.46%. This is a small improvement, still short of an accurate posterior. These tests differ from the 1,000 above, so use the paired results of this paragraph to compare old and new. The candidate does not overwrite the original weights. Usage:

```bash
python run.py predict-temperature observations.npz --checkpoint results_temperature/improvement/fresh/model.pt --output results_temperature/improvement/prediction.npz
```

The second round adds a curved posterior and a control: a Gaussian trained further with the same budget. On new independent tests, the model of the previous round and the curved candidate have RMSE of β(t) 0.07570 and 0.07384, correlation for α 0.7788 and 0.7878, and interval coverage for β(t) 79.99% and 83.88%. Extreme curves in this batch have a large effect on the RMSE, so compare only within the same test set. The point estimates of the curved model and of the Gaussian with the same budget have almost the same error; the main gain is in the intervals. An accurately recovered posterior cannot be claimed. Separate entry point for predictions:

```bash
python run.py predict-temperature-curved observations.npz --output results_temperature/curved/prediction.npz
```

## Checks and earlier records

```bash
python tests/check_elbo_only.py
python tests/check_curved_elbo.py
python tests/check_mixture_elbo.py
python tests/check_colab_alignment.py
```

For the data seeds, the training constraints, and the records of each stage, see the [experiment record](results_elbo/PROTOCOL.md). The scripts named in earlier reports are now in `src/`; add the prefix `src/` to the original commands to run them from the root. Outputs of the earlier Colab are not outputs of the latest two-parameter experiments.

## Brownian interval coverage update

See [posterior and calibration results](results_brownian/precision/REPORT.md). On 4096 fresh curves: previous 73.55%, new raw posterior 77.84%, independently calibrated intervals 89.93%. Calibration uses separate simulated beta truth; these are marginal coverage intervals, not corrected Bayesian credible intervals.

## Observation-only MCMC diagnosis

[20-case reference comparison](results_brownian/mcmc/reference/REPORT.md): four HMC chains per case, all pass the prespecified rank-Rhat/ESS checks. Truth is excluded from sampling and center/scale attribution. VAE interval posterior mass under the reference is 73.67%; swapping only the log-center gives 85.96%, only the log-SD gives 77.77%. This suggests mean error is a larger contributor in this small diagnostic set, with residual scale error. No VAE update or truth calibration is performed.

## Same-family observation-only local refinement

[Local refinement report](results_brownian/local_precision/REPORT.md): keeping the rank-24 posterior family unchanged, per-case observation ELBO optimization improves reference posterior mass from 73.67% to 85.83% (mean only) and 87.44% (mean plus precision). Standardized center RMS error falls from 1.004 to 0.110 and 0.062. Neither true beta nor MCMC samples enter optimization. This diagnoses a substantial amortized inference gap on the 20 cases; it does not update the encoder or establish new-case calibration.

## Current Brownian VAE: temporal encoder

The default `predict-brownian` command now uses the validation-selected temporal encoder. On 2048 fresh curves, raw interval coverage improves from78.23% to84.14%, compared with81.22% for equal-budget continued MLP training. Beta RMSE improves from0.13080 to0.12127. See [the model report](results_brownian/temporal/REPORT.md). Prediction remains one forward pass, without per-case optimization or calibration. Coverage remains below90%.

## Latest default: repeated temporal continuation

The default Brownian VAE now uses `results_brownian/temporal_repeat/seed157/model.pt`, selected by validation ELBO. [Three-seed continuation report](results_brownian/temporal_repeat/REPORT.md): on4096 fresh paired test curves, full-period coverage83.79% to84.24%, late60-day coverage80.30% to81.00%, and RMSE0.11567 to0.11436. The three continuation seeds give similar small gains. This is repeatability from the same warm start, not independent initializations; undercoverage remains. All results are uncalibrated, single-forward inference.

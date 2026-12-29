> Current entry point: [`../CURRENT/README.md`](../CURRENT/README.md). The text below is an earlier record; for what is current or latest, see that page.

Latest alpha-focused experiment: [Alpha-priority training and independent confirmation](alpha_priority_20261013/confirmation/REPORT.md). Alpha distribution remains unchanged. A frozen candidate improves alpha RMSE by 1.23% on4096 new confirmation cases, with correlation0.575→0.584. Beta RMSE rises slightly; the prespecified beta non-inferiority gate fails. Candidate retained; default remains the wake-trained model below.

# Current default: wake-trained conditional VAE

Checkpoint: `results_brownian/joint_iwae_20261013/wake/model.pt`, selected by counts-only validation before any test generation. On the same 2048 fresh tests, alpha 90% coverage improves 81.05%→87.26%, beta pointwise coverage 84.32%→88.40%, with better interval scores. Point RMSE remains nearly unchanged; undercoverage persists. Training changes to reweighted wake updates, with unchanged architecture, posterior family, decoder, priors and single-forward prediction. No parameter labels, external teacher, post-hoc interval scaling or prediction-time importance correction. IWAE and ordinary controls are retained and reported. [Report](joint_iwae_20261013/REPORT.md).

# Previous default: temporal attention conditional VAE

Checkpoint: `results_brownian/joint_attention_20261013/attention/model.pt`, selected by counts-only validation. On 1024 fresh paired tests, beta RMSE 0.129319→0.128804; matched ordinary continuation reaches 0.128827, so the attention-specific gain is tiny. Coverage is effectively unchanged (alpha 80.18%, beta pointwise 84.01%). Same posterior family, decoder, priors and single-forward prediction. No parameter labels, teacher, calibration or prediction-time optimization. This does not solve undercoverage. [Report](joint_attention_20261013/REPORT.md).

# Previous default: continued conditional VAE

Checkpoint: `results_brownian/refinement_balanced_20261013/ordinary/model.pt`. Counts-only validation selected ordinary continuation over deeper local-refinement/distillation and the previous model. On 1024 new paired tests, alpha coverage 83.20%→84.08%, beta pointwise coverage 84.62%→85.24%; RMSE 0.033060→0.032908 and 0.114907→0.114534 respectively. Improvement is modest; beta RMSE change is not resolved by the paired bootstrap interval. Same architecture and single-forward prediction, no truth labels, posterior teacher, calibration or prediction-time optimization. [Report](refinement_balanced_20261013/REPORT.md).

Previous direct VAE experiment: [Full joint precision](joint_fullprecision_20261013/REPORT.md). Single-forward VAE only, no post-hoc importance correction. On2048 fresh cases, the new structure is nearly tied with matched continuation (alpha coverage82.76% vs82.67%, beta84.50% vs84.41%). No substantial structural benefit; candidate retained, default unchanged at that stage.

Latest optional experiment: [VAE-assisted joint importance correction](joint_importance_20261013/REPORT.md). On512 fresh cases, alpha coverage80.08%→88.09%, beta82.71%→88.65%, with lower RMSE and interval scores. However46 cases trigger unstable-weight diagnostics. This adds sampling and SIR evaluations; it is not the one-pass VAE or particle filtering. Default weights and predictions remain unchanged. Experimental CLI: `--importance-draws 4096` (inspect reliability flags).

# Previous default: alpha-dependent conditional uncertainty

Checkpoint: `results_brownian/joint_conditional_20261013/conditional/model.pt`, selected by validation counts ELBO. Fresh2048-case paired evaluation gives alpha coverage80.62%→81.59%, beta83.78%→84.26%, with modest reductions in RMSE and interval scores. Matched continuation performs nearly identically; new structural benefit is not established. No true-parameter labels, teacher, calibration, or local fitting. Undercoverage persists. [Report](joint_conditional_20261013/REPORT.md) | [Comparison](joint_conditional_20261013/comparison.png)

# Previous default: jointly trained encoder

Checkpoint: `results_brownian/joint_end_to_end_20261012/joint/model.pt`. Previously frozen encoder layers now train jointly using counts-only ELBO. A validation-selected update gives modest improvement on2048 fresh tests: alpha coverage79.39%→80.27%, beta82.92%→83.73%, with lower RMSE and interval scores. Undercoverage remains. No labels, teacher, calibration, or prediction-time fitting. [Report](joint_end_to_end_20261012/REPORT.md) | [Comparison](joint_end_to_end_20261012/comparison.png)

## Earlier results and diagnostics

Latest same-model diagnosis: [Unknown-alpha Brownian-beta reference](joint_reference_20261012_fine/REPORT.md). All 32 four-chain references passed convergence checks. VAE alpha intervals are typically narrower and centers differ; counts-only local center optimization reduces center discrepancy by 38.4%. This is diagnostic evidence, not an upgraded production model or new population coverage benchmark.

Earlier code/numerical audit: [2026-10-12 SIR/VAE audit](audit_20261012/REPORT.md). Frozen simple-SIR reference check, joint encoder diagnostic, and integration-accuracy findings; production weights unchanged.

## Latest stability check

Three independent seeds of the curved training stage (shared frozen warm start) reproduced alpha coverage79.44%–79.74% and beta coverage83.14%–83.22% on a new common2048-epidemic test. All improved RMSE and interval scores relative to the previous coupled model, while undercoverage remains. The current default checkpoint is unchanged. [Repeated-seed report](joint_alpha_repeat/REPORT.md) | [Stability plot](joint_alpha_repeat/stability.png)

# Previous default: curved joint posterior for unknown alpha and beta(t)

Previous default checkpoint: `results_brownian/joint_alpha_curved/model.pt`.

The VAE learns a nonlinear joint posterior from120 reported daily counts. Alpha is an unknown constant recovery rate per epidemic; beta varies over time. The original generative model and priors are unchanged. No temperature input, parameter labels, hidden-state observations, MCMC teacher or truth-based calibration are added. Other previously fixed SIR parameters remain fixed.

On the same new2048-epidemic test, alpha90% coverage improved61.47%→80.47%, beta pointwise coverage73.01%→83.19%, alpha RMSE0.03903→0.03519, beta RMSE0.12954→0.12355. Coverage remains insufficient for a claim of calibrated90% intervals. Selection used validation counts ELBO before generating the test.

[Current report](joint_alpha_upgrade/REPORT.md) | [metrics](joint_alpha_upgrade/metrics.json) | [frozen selection](joint_alpha_upgrade/selection.json)

```bash
python run.py predict-brownian your_counts.npy --output joint_prediction.npz
```

Outputs include beta and alpha posterior means and90% intervals. Prediction uses all120 days (smoothing), one encoder call per batch, and deterministic posterior integration; no per-case optimization. The joint-alpha path rejects the legacy calibration flag.

## Historical versions below (not the current default)

# Previous version: jointly estimate alpha and beta(t)

Previous checkpoint: `results_brownian/joint_alpha_coupled/model.pt`. Alpha is now unknown but constant within an epidemic, with log(alpha) prior N(log(0.2),0.2^2), matching the earlier temperature experiment. Beta remains Brownian in log space. The shared Gaussian posterior represents dependence between alpha and the beta trajectory.

Training uses only ordinary observation ELBO. No parameter labels, teacher posterior, calibration or per-case fitting. Single forward inference returns `alpha_mean`, `alpha_lo90`, `alpha_hi90`, `beta_mean`, `beta_lo90`, `beta_hi90`, and `beta_alpha_log_correlation`.

```bash
python run.py predict-brownian counts.npy --output results_brownian/joint_prediction.npz
```

[Joint model report](joint_alpha_coupled/REPORT.md): on2048 held-out simulations with unknown alpha, alpha correlation0.448, RMSE0.03739, interval coverage62.16%; beta RMSE0.14510, interval coverage72.65%. These are inadequate uncertainty estimates and should be described as an experimental model. Do not carry over the fixed-alpha84% coverage claim.

For the old known-alpha control, explicitly use `--checkpoint results_brownian/temporal_repeat/seed157/model.pt`. Rho, k, population, initial infections and beta volatility remain known. No temperature is used.

---

# Brownian log β experiment without temperature

The first step estimates only the 120-day path of β. Fixed: α=0.2, ρ=0.1, negative binomial dispersion k=10, population 100000, 20 initial infections; the standard deviation of the daily random increments of log β is fixed at 0.05. Initial value log β₀ ~ N(log(0.35), 0.25²). No temperature input.

The simulator and the SIR decoder use the same mechanism; β is constant within each day, with two Euler substeps per day. This is a daily-grid model of Brownian log β; it does not assume that β itself follows a Brownian motion, which could be negative.

w₀ and the following 119 standardized increments have independent N(0,1) priors. The encoder reads the complete case series and returns q(w|y)=N(μ,diag(s²)+UUᵀ), where U has 8 columns. Summing the increments gives the path of β and keeps the correlation over time. The training objective is the expected log-likelihood of the cases minus the exact Gaussian KL; no path labels, no supervised parameter loss, and no KL warmup are used. The posterior family is still limited, so the coverage must be tested.

This is retrospective smoothing of the complete series, not real-time filtering. The current experiment has no comparison with particle methods.

## Usage

Run in the project root, in the epidemic environment with PyTorch:

```bash
python run.py experiment-brownian
python run.py predict-brownian counts.npy --output results_brownian/prediction.npz
python tests/check_brownian_beta.py
```

The environment on this computer is `/opt/anaconda3/envs/epidemic/bin/python`. The input cases have shape `(120,)` or `(N,120)`; the output is the posterior mean of β and daily 90% intervals. Existing trained weights cannot be overwritten; give new experiments a new folder with `--out`.

Default run: 2048 training curves, 256 validation curves, 512 test curves, 60 epochs. Data seeds 71001/71002/71003, model seed 73; the weights are chosen by the ordinary ELBO on the validation set only, and the test set is evaluated afterwards. Training uses a fixed data set. Using the same test seed again is not a new independent evaluation.

Results: [first report](pilot/REPORT.md), [recovery figure](pilot/beta_recovery.png), [metrics](pilot/metrics.json). The figure always shows the first 6 test curves.

Still to check: accuracy of the numerical integration, stability over several training seeds, other fluctuation sizes, calibration of the intervals, and a comparison with a particle smoother under the same conditions. Unknown α or a temperature term come after that.

## Second round: diagnosis of the low coverage

`python run.py improve-brownian` starts from the weights of the first round and compares continued training on the original data with new simulated data in every epoch. Both arms have the same budget and optimizer settings; the model is chosen on the validation set before the new test set is used. First-round results are not overwritten. See the [second report](continuation/REPORT.md).

`python run.py diagnose-brownian` takes the model chosen in the second round and, on 32 further diagnostic curves, compares curve-by-curve optimization of the original posterior family with that of a full-covariance Gaussian. It serves to locate the limitation and is not a new way of predicting with the encoder.

Candidate of the second round (the validation set chose fresh; the test results were not used to choose):

```bash
python run.py predict-brownian counts.npy --checkpoint results_brownian/continuation/fresh/model.pt --output results_brownian/new_prediction.npz
```

The 90% coverage on the new test set is 74.17%, still clearly too low; this candidate does not replace the default first-round weights.

## Posterior structure and independent calibration

The Markov-precision attempt worsened coverage and is retained as a failed comparison in `markov/REPORT.md`. The low-rank information posterior in `precision/REPORT.md` improves raw coverage to about 78%. Ordinary ELBO training uses no beta labels.

After freezing the model, per-day split conformal calibration uses beta truth from 2048 separate simulated curves. On 4096 new test curves, coverage is 89.93%, with mean width 0.29636 versus raw width 0.18162 (about 63% wider). This does not repair the posterior distribution.

```bash
python run.py predict-brownian counts.npy --checkpoint results_brownian/precision/model.pt --calibration results_brownian/precision/calibration.json --output results_brownian/prediction_calibrated.npz
```

Outputs retain raw `beta_lo90` and `beta_hi90`, adding `beta_calibrated_lo90` and `beta_calibrated_hi90`. Point estimates do not change. Calibration is bound to the checkpoint hash. The default checkpoint remains unchanged.

Coverage concerns each fixed day marginally across exchangeable epidemic curves. It is not simultaneous path coverage, conditional coverage given one case series, or a guarantee for real data or a different simulator/prior.

## Observation-only reference posterior

See [MCMC report](mcmc/reference/REPORT.md). Twenty cases were fixed before fitting (seed107001). Four chains each, 1000 warmup + 2000 saved draws per chain. The frozen uncalibrated VAE supplies only a fixed preconditioner and dispersed initialization; it does not alter the posterior target. The sampler accepts observations only. Truth is stored separately and read only after diagnostics.

Build the exact-model C++ likelihood/gradient and run from project root:

```bash
clang++ -O3 -std=c++17 -dynamiclib src/brownian_mcmc_core.cpp -o results_brownian/mcmc/core.dylib
python tests/check_brownian_mcmc.py
python run.py compare-brownian-mcmc
python run.py analyze-brownian-mcmc
```

Existing reference output is protected from overwrite. `observations.npy` is the sampler input; `evaluation_truth.npz` is for final evaluation. `samples.npz` contains raw samples, `diagnostics.json` the prespecified gate, and `attribution.json` the center/scale comparison against reference posterior samples without truth. The methods remain subject to convergence diagnostics and are not a proof of exact sampling.

## Same-family local optimization diagnosis

[Report](local_precision/REPORT.md). Starting from each encoder output, optimize 20 independent sets of variational parameters, either mean only or mean and rank-24 precision. Same observation ELBO and same variational family; 1500 steps each. Selection uses observation ELBO only, not MCMC or true beta. Only after both arms finish does evaluation read the MCMC reference. No truth file or calibrator is read at any stage.

```bash
python tests/check_brownian_local.py
python run.py refine-brownian-local
python run.py evaluate-brownian-local
```

Requires the compiled core from the MCMC experiment. Existing optimization output is protected against overwrite. `initial.pt`, `mean_only.pt`, and `mean_and_precision.pt` store the per-case distributions, not general-purpose encoders. They must not be used as models for unrelated new cases. The deployed encoder remains unchanged.

Reference mass improves to 87.44%, but this is not true-parameter coverage. Remaining differences, especially later in time, may reflect optimization limits and/or variational-family limits. More diverse new cases are needed before generalizing.

## Current default: temporal VAE encoder

The default Brownian prediction checkpoint is now `results_brownian/temporal/temporal/model.pt` (selected on validation ELBO before test generation). The original checkpoints remain available through `--checkpoint`. This replaces the previous pilot default only for the Brownian command; constant-beta and temperature models are unchanged.

```bash
python run.py predict-brownian counts.npy --output results_brownian/new_prediction.npz
```

The model performs one fixed forward computation per batch; no SIR solving, iterative optimization, MCMC or calibration at prediction. The temporal encoder uses only transformations of observed cases, time positions and a frozen encoder initial estimate. Its trainable parameters are learned using ordinary observation ELBO. The posterior family and all physical assumptions are unchanged.

[Report](temporal/REPORT.md): fresh2048-curve test coverage84.14%, RMSE0.12127; old encoder78.23%/0.13080; equal-budget old-encoder continuation81.22%/0.12763. This is a single-training-seed result, not a guarantee of90% calibration or real-data performance.

`python run.py train-brownian-temporal` reproduces both training arms into a new, protected output directory when no previous output exists. Training uses the verified compiled SIR likelihood when available, with the original PyTorch decoder as a fallback. Prediction requires neither the compiled routine nor MCMC artifacts.

## Latest default after three continuation seeds

The current default is now `results_brownian/temporal_repeat/seed157/model.pt`. The previous temporal checkpoint remains available through `--checkpoint`. Architecture, prior, decoder and inference are unchanged.

Three runs start from the same previous weights and vary simulated training data, ordering and Monte Carlo seeds;60 more epochs each. Each run selects on a new1024-curve validation set, and final candidate ranking uses128 Monte Carlo draws before generating the4096-curve test set. True beta is used only for test evaluation. No calibration, per-case optimization or MCMC supervision.

[Report](temporal_repeat/REPORT.md): all three candidates show small similar gains, with late60-day coverage around80.91% to81.00% versus80.30% previously. The selected seed157 improves full coverage83.79% to84.24%; late RMSE0.15416 to0.15239; late mean interval width0.27688 to0.27966. The remaining undercoverage is substantial.

```bash
python run.py predict-brownian counts.npy --output results_brownian/prediction_latest.npz
```

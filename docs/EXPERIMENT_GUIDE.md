# Note on the reorganization

This page keeps the detailed record of the experiments. The current code is in `src/`, the earlier Colab in `notebooks/`; all commands below run from the project root. The old conditional VAE is in `archive/conditional_vae/`, discontinued attempts in `archive/unused_inference/`.

# Hybrid SIR-VAE project


## Current result: observations and ELBO only, coverage still too low

Most recent: [comparison of the number of draws in training](../results_elbo/sampling_ablation/evaluation/REPORT.md):
on a new batch of 2,000 curves, the default hybrid has an RMSE of 0.01909 and a coverage of 88.15% for α;
after continued training, the version with 8 draws has 0.01898 and 88.40%, the version with 32 draws 0.01896 and 88.75%.
More draws do reduce the noise of the training gradient, but the gain in accuracy over 8 draws is very small, so the problem cannot be called solved.
The validation set chose the candidate with 32 draws; its weights are saved separately in `results_elbo/sampling_ablation/mc32/model.pt`.
The default weights for inference were not replaced, and all training still uses only the ELBO of the observations.

The round before: [single-factor comparison with new training curves in every epoch](../results_elbo/fresh_ablation/evaluation/REPORT.md):
on another 2,000 new curves, the original hybrid has an RMSE of 0.01923 and a 90% coverage of 88.30% for α;
the version trained on new data, chosen on the validation set, has 0.01912 and 88.35%. The control with the same budget on fixed data has
0.01918 and 88.70%. New data improve the point estimates slightly but not the coverage, so this is **not a complete solution**.
The candidate is saved in `results_elbo/fresh_ablation/hybrid_fresh/model.pt`; pass it explicitly with
`infer_elbo_only.py --checkpoint`. This time neither the default weights nor the model structure changed.

The current entry point for inference is `infer_elbo_only.py`. By default it reads the model chosen on the validation set,
`results_elbo/curved_hybrid/model.pt`. It estimates β and α only, with known fixed ρ=0.10, k=10;
the decoder of neural network + SIR is kept. Training uses the ELBO only, the test runs the encoder once,
no true parameters/reference posteriors are given, and no curve is optimized separately.

On the third batch of 1,000 completely new test curves, α has a correlation of **0.881**, an RMSE of **0.0192**, and a
90% interval coverage of **86.9%**. The point estimates are better, but the posterior still covers too little, so this **cannot be called a complete solution**.
See the [final full report](../results_elbo/final_holdout/REPORT.md) and the
[constraints of the experiment and separation of the data](../results_elbo/PROTOCOL.md).

Entry points for training: `train_elbo_only.py` (basic training), `train_curved_elbo.py` (comparison of posterior shapes);
`train_mixture_elbo.py` is a mixture-posterior candidate that the validation set did not choose. The models and reports of each stage are kept,
the first two test batches became development records, and the final choice was fixed before the third test batch was generated.
On the same final data, the numerical reference for the pure SIR model has a correlation of 0.893, an RMSE of 0.0183, and a coverage of 88.5% for α;
it has no neural residual and cannot be called the exact posterior of the complete hybrid.

A further [diagnosis of the frozen model](../results_elbo/diagnosis/REPORT.md) shows that the median interval width of the curved posterior for the pure SIR model
already reaches 99.6% of the reference, while an error of the center remains. Low coverage therefore does not simply mean that
the intervals are too narrow. The third batch now serves for development and diagnosis; later training updates are evaluated on new held-out data.

Posterior-guided training and curve-by-curve optimization were tried before. These attempts are kept separately and are not part of the uploaded
ELBO approach; their results must not be presented as results of the current model. The three-parameter version below, aligned with the Colab,
is kept as an earlier baseline and must not be mixed with the latest two-parameter experiments.

## Baseline aligned with the original three-parameter Colab

- `sir_hybrid_vae.py`: trains, evaluates, and saves the model.
- `Hybrid_SIR_VAE_report.ipynb`: Colab that runs on its own, with the same model and the configuration of the main experiment.
- `SIR_VAE_report_revised.ipynb`: accompanying description of the project.
- `tests/check_colab_alignment.py`: compares the simulator, decoder, ELBO, and gradients with the saved original Colab.

## Model and parameters

The model follows the Colab that contains code: the encoder approximates the joint posterior of β, α, ρ; the decoder first sets
β(t)=β·exp(0.5 f(t)) and then solves the SIR model. f(0)=0, the residual latent variable has 4 dimensions, and the posterior of the physical parameters is a full-covariance Gaussian.

| Item | Common setting |
|---|---|
| Population / initial infections / observed days | 100,000 / 20 / 120 |
| Training / validation / test | 16,000 / 2,000 / 500 (data size in the project report) |
| β, α, ρ prior medians | 0.35, 0.20, 0.10 |
| Prior standard deviations of the logs | 0.25, 0.20, 0.30 |
| Observations | negative binomial; k=10 in the simulation, inference learns a global k |
| Objective / epochs | ordinary ELBO / 120 |
| batch / learning rate | 128 / 0.002, cosine decay |
| KL warmup / early stopping | off / off, weights of the last epoch |
| Seed / offset of the observation seed | 0 / 999, as in the original Colab |
| Posterior draws of the parameters | 400 |

ρ is a positive reporting factor; the current lognormal prior does not restrict it to values below 1.
The point estimates are means of posterior draws; the reconstruction plots show the fitted curves that the decoder returns for the mean of the latent variables.

## Running

```bash
/opt/anaconda3/envs/epidemic/bin/python src/sir_hybrid_vae.py
```

New files have the prefix `results_hybrid/colab_aligned`; the output is the model, the figures, and `_metrics.json` with the complete configuration and the metrics of each parameter. By default, training does not continue from earlier models.

To reproduce the data size of the main experiment in the original Colab:

```bash
/opt/anaconda3/envs/epidemic/bin/python src/sir_hybrid_vae.py --n_train 8000 --n_val 600 --n_test 600 --out results_hybrid/colab_original
```

The scan over the intervention strength in the notebook is a separate experiment: 3,000/400/400 curves per group, 50 epochs, with the settings of the original Colab.

## State of the results and history

The full training with the common configuration has not been done; old outputs and conclusions that no longer hold were removed from the notebook.
The earlier `sir_final2` is an experiment with a correction of the observed curve of 0.3 and IWAE=5; its correlations 0.968/0.771/0.946/0.964
are not results of the new configuration. The earlier weights and figures in `results_hybrid/` are kept; the code, notes, and Notebook
from before the change are in `archive/pre_colab_alignment/`. The two original Colabs on the desktop were not changed.

## Limits of the posterior diagnosis

The simulator has no neural correction and a fixed k=10, so the current hybrid is not yet a strict comparison under the same model.
`check_posterior_vs_grid.py` uses a grid that ignores the neural correction and is only a constant-SIR reference; by default it refuses
to treat a checkpoint with the residual switched on as the exact posterior of the complete model. To study the reference of this different model on purpose,
add `--allow_reduced_reference` and check the convergence in grid resolution and range yourself.
α is recovered less well for reasons that are not yet known; a theoretical limit cannot be claimed.

## Other files

`vae_full.py` and `simulate_data/` belong to the old conditional VAE project and were not changed this time.
Earlier checkpoints are loaded for diagnosis with the old offset 12345 of the observation seed and the old validation split, so that old data are not rebuilt with new rules.

## Project background

Earlier work explored parameter inference for a stochastic age- and household-structured SIR model, using a tau-leap simulator and a conditional VAE trained on simulated data. An ABC-MCMC baseline is planned but not yet implemented. The current aligned experiment above uses a homogeneous SIR mechanism.

Tools: Python, PyTorch, NumPy, Pandas.

## Use and reproduction of the two-parameter model

Needs Python, PyTorch, NumPy, and Matplotlib. Run from the root of the repository.
The input `counts.npy` holds one series `(120,)` or several `(N, 120)` of non-negative daily case counts.

```bash
# Current default model: inference with one pass of the encoder
python src/infer_elbo_only.py counts.npy

# Explicit use of the latest experimental candidate (the default model has not been replaced)
python src/infer_elbo_only.py counts.npy --checkpoint results_elbo/sampling_ablation/mc32/model.pt

# Check the ordinary ELBO, the posterior transformation, and the inference with one pass of the encoder
python tests/check_elbo_only.py
python tests/check_curved_elbo.py
python tests/check_mixture_elbo.py
```

`experiment_alpha.py` provides the two-parameter simulator and helper functions for the grid diagnosis of the pure SIR model.
Training goes in this order: `train_elbo_only.py`, `train_curved_elbo.py`,
`train_fresh_elbo.py`, `train_sampling_elbo.py`; for the parameters and data seeds see the
[experiment record](../results_elbo/PROTOCOL.md). The saved weights, metrics, synthetic test data, and reports are in
`results_elbo/`. Once an earlier test set has been used for diagnosis, it is marked as development data; running the evaluation script again
does not give new, unused test data.

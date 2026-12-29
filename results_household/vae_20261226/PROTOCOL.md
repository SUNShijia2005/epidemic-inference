# Household model: comparison of the VAE, HMC, and ABC-MCMC (protocol)

Written before the main training and comparison (2026-12-26 01:30, New York time).

Already done at that time: the network and the training length were settled on development data (training seeds 9001–9101, validation seed 1710001, 4 trial outbreaks with seed 1700110). For the 32 test outbreaks of `identifiability_20261226`, only the convergence of HMC had been looked at, not the parameter results, and neither the VAE nor ABC had been run on them.

## Question

In the model with households, can a VAE trained without parameter labels give the same posterior as HMC? Can ABC-MCMC? How much time does each need?

## Three methods with the same model and the same data

For the model, the priors, and the kinds of data A–D, see `../identifiability_20261226/PROTOCOL.md`.

**VAE** (`src/household_vae.py`, `src/household_vae2.py`, `src/train_household_vae.py`)

- First stage: the network reads the data once and returns the posterior directly. The posterior mean of βc(t) is written as the βc(t) that keeps the same infection curve for given α, SAR, ψ, plus a small learned correction.
- Second stage: at 7 fixed points on the answer of the first stage, the model computes log p(z, data) − log q(z). For an exactly right answer it would be the same everywhere. A small network corrects the answer from the differences, in two rounds. Inference takes 14 more likelihoods with gradients per outbreak.
- Training uses only simulated case counts and household tests, with the ELBO as objective; at the end the second stage is trained for another 10 epochs with the same reweighted wake objective as before. No parameter labels, no HMC results, no calibration, no importance weighting at inference.
- One network for each kind of data: first stage 120 epochs, second stage 20 + 10 epochs, with 1,024 newly simulated outbreaks per epoch. Seeds 2101 (A), 2201 (B), 2301 (C), 2401 (D). A and D get two more seeds (2102, 2103, 2402, 2403) to see how much training runs differ. The main result always uses the first seed; none is picked.
- 4,000 independent draws per outbreak. The results of the first stage alone are reported too, to show how much the second stage contributes.

**HMC**: the results of `identifiability_20261226` are used directly.

**ABC-MCMC** (`src/household_abc.cpp`)

- As in the improved version of December 25: 12 ten-day case totals, Gaussian kernel, h = 0.5, 16 simulated data sets per curve, 8 chains.
- The household tests enter through 3 learned summaries: a small network predicts α, SAR, ψ from the totals of the household tests, trained on 200,000 simulations from the prior (this step needs parameter labels, as is usual in semi-automatic ABC).
- Only A and D, 32 outbreaks each. A: 10,000 warmup steps, 40,000 kept. D: 5,000 warmup steps, 20,000 kept (each step simulates 16 more sets of household tests, which is much slower; in the trials 20,000 steps were enough for convergence).
- This item was changed at 01:40, before any main run of the VAE or ABC had started.

## Test data

- Main comparison: the 32 outbreaks in `identifiability_20261226/data.npz`; the model set with all four kinds of data, the exact set for the VAE and HMC only.
- In addition: 256 new outbreaks (seed 1720001) with the VAE only, for the error against the truth; the exact posterior is computed by importance sampling and serves only as a reference answer, not as a result of the VAE.

## Evaluation

- Distance from HMC: difference of the posterior means ÷ HMC posterior standard deviation (as RMS), ratio of the posterior standard deviations, one-dimensional Wasserstein distance ÷ HMC posterior standard deviation. Parameters: log α, logit SAR, ψ, log βc(t).
- Distance from the truth: RMSE of the posterior mean, coverage of the 90% intervals.
- Time: measured separately, two CPU cores.
- Criteria set in advance: if the RMS difference of the means is below 0.2 standard deviations and the ratio of the standard deviations lies within 0.9–1.1, the result is called nearly the same as HMC; otherwise the difference is reported as it is.

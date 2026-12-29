# Using the new two-stage VAE on the original model (protocol)

Written before the main training (2026-12-26 01:42, New York time).

**Why:** the household model needs a more accurate form of the posterior (see `results_household/vae_20261226/PROTOCOL.md`). It can also be used on the original model with only α and β(t). The RMSE of α with the original VAE is 7.6% higher than with HMC; the question here is whether the new method narrows this gap.

**What stays the same:** the model, the priors (also that of α), daily case counts only, training with the ELBO plus reweighted wake, no labels, no HMC results, no weighting at inference.

**What changes:** the network, the form of the posterior, and the correction in the second stage (`src/counts_vae.py`, `src/counts_match.cpp`, `src/household_vae.py`, `src/household_vae2.py`).

**Training:** 120 + 20 + 10 epochs with 1,024 outbreaks each. Seeds 3101, 3102, 3103, all reported. The main model is the one with the lowest bound on the validation set. The network and the training length were settled on development seed 3001 and validation seed 1710001.

**Test:** the same data as on December 24: 4,096 outbreaks (seed 1600001) and the 256 outbreaks with HMC results (seed 1610001). These data were used before to evaluate the old models, not to design or choose the new network.

**Comparison:** with the five seeds of the old VAE (911–915) and with HMC. Measures: RMSE of α, β(t), R(t), 90% coverage, slope of α; on the 256 outbreaks, difference of the posterior means from HMC ÷ HMC standard deviation, and ratio of the standard deviations.

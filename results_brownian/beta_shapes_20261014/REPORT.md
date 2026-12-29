# Sinusoidal and step tests of β(t) · 2026-10-14

The default wake model is used; nothing was trained and the default was not replaced. Only the cases are given as input for inference. k=0.5, 120 days. The sinusoid is a half wave; the step rises on day 30 and falls to 0 on day 90. α was drawn once from the original distribution, 0.2351745, and is shared by both examples; the encoder was not told. Random seed 1550001; no selection and no redraws.

| One fixed example | RMSE of the β path | Pointwise 90% interval coverage over 120 days | Estimate of α | Total reported cases |
|---|---:|---:|---:|---:|
| Sinusoidal | 0.124552 | 70.00% | 0.245952 | 7534 |
| Step | 0.174998 | 16.67% | 0.248016 | 3606 |

This is only one example of each shape, not an assessment of overall accuracy. The prior used in training is a positive log-Brownian path: exact zeros are outside its support, and the large jumps of the step do not match its typical changes. On all days with zero, a positive posterior interval necessarily misses 0, so the coverage cannot be compared directly with tests on the original distribution.

Part of the sinusoidal trend is recovered, but the start and the end are overestimated; the rise of the step is smoothed and delayed, and its fall is visible but does not return to 0. Two examples alone cannot separate the contributions of the prior, the amortization error, and the limited information in the cases. When there are few cases, at the beginning and the end, the information about β is especially limited.

The data use the existing deterministic SIR (N=100000, I0=20, 2 substeps per day), reporting rate 0.1, and negative binomial dispersion 10; no infections were imported and the initial conditions were not changed. The deterministic SIR allows fractional numbers of infections, so during the waiting period of the step the epidemic cannot die out as in a stochastic process of individuals, even when I is very small. The original lower bound 1e-6 of the observation mean is kept; the true β is still exactly 0 and was not replaced by an epsilon.

Checked: the entry point with explicit β agrees value by value with the original simulator on paths from the original prior; outputs are finite, interval bounds are in order, the hash of the weights is unchanged, and the figures were inspected by eye. Script: src/evaluate_beta_shapes.py (run from the root; it refuses to overwrite an existing output folder). The protocol, raw cases, true values, predictions, and metrics are in this folder.

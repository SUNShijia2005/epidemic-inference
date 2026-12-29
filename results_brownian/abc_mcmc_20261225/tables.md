## accuracy

| Method | α RMSE | α MAE | α r | β(t) RMSE | β(t) MAE | β(t) r | R(t) RMSE | R(t) MAE | R(t) r |
|---|---|---|---|---|---|---|---|---|---|
| HMC (reference) | 0.0327 | 0.0259 | 0.627 | 0.118 | 0.073 | 0.773 | 0.565 | 0.313 | 0.846 |
| VAE | 0.0352 | 0.0281 | 0.548 | 0.119 | 0.075 | 0.767 | 0.581 | 0.324 | 0.835 |
| Standard ABC-MCMC | 0.0344 | 0.0268 | 0.581 | 0.122 | 0.076 | 0.756 | 0.608 | 0.347 | 0.818 |
| Standard ABC + regression correction | 0.0330 | 0.0263 | 0.619 | 0.120 | 0.075 | 0.767 | 0.585 | 0.325 | 0.834 |
| Improved ABC-MCMC | 0.0330 | 0.0258 | 0.617 | 0.119 | 0.074 | 0.768 | 0.580 | 0.322 | 0.836 |
| VAE, five seeds | 0.0352–0.0358 | 0.0281–0.0287 | 0.523–0.548 | 0.119–0.120 | 0.075–0.076 | 0.762–0.767 | 0.581–0.586 | 0.323–0.325 | 0.833–0.835 |

## ratio

| RMSE relative to HMC | α | β(t) | R(t) |
|---|---|---|---|
| VAE | +7.6% (+3.0 to +12.7) | +0.9% (-2.1 to +3.9) | +2.8% (-1.2 to +7.3) |
| Standard ABC-MCMC | +5.3% (+1.5 to +9.2) | +3.1% (-0.1 to +6.2) | +7.7% (+1.7 to +13.4) |
| Standard ABC + regression correction | +0.9% (-0.9 to +3.0) | +1.4% (-0.5 to +3.2) | +3.6% (+0.9 to +6.3) |
| Improved ABC-MCMC | +1.0% (-0.6 to +2.6) | +0.9% (-0.6 to +2.2) | +2.6% (+0.3 to +5.0) |

## pairs

| RMSE ratio | α | β(t) | R(t) |
|---|---|---|---|
| VAE / standard ABC | 1.022 (0.982–1.067) | 0.979 (0.950–1.008) | 0.955 (0.910–1.003) |
| VAE / standard ABC + regression correction | 1.066 (1.023–1.113) | 0.995 (0.966–1.027) | 0.992 (0.948–1.036) |
| VAE / improved ABC | 1.065 (1.023–1.113) | 1.000 (0.976–1.025) | 1.002 (0.970–1.040) |
| improved ABC / standard ABC | 0.960 (0.929–0.990) | 0.979 (0.956–1.002) | 0.953 (0.913–0.996) |

## uncertainty

| Method | α coverage | α interval width | β(t) coverage | β(t) interval width | R(t) coverage | R(t) interval width |
|---|---|---|---|---|---|---|
| HMC (reference) | 89.1% | 0.102 | 88.8% | 0.296 | 89.5% | 1.30 |
| VAE | 88.7% | 0.103 | 88.4% | 0.295 | 88.9% | 1.29 |
| Standard ABC-MCMC | 90.2% | 0.111 | 90.5% | 0.316 | 92.4% | 1.53 |
| Standard ABC + regression correction | 88.7% | 0.104 | 89.1% | 0.303 | 89.5% | 1.34 |
| Improved ABC-MCMC | 90.2% | 0.104 | 89.3% | 0.300 | 90.2% | 1.34 |
| VAE, five seeds | 86.3%–88.7% | 0.103–0.105 | 88.0%–88.6% | 0.295–0.296 | 88.8%–88.9% | 1.27–1.29 |

## levels

| Method | α 50% | α 80% | α 95% | β(t) 50% | β(t) 80% | β(t) 95% | R(t) 50% | R(t) 80% | R(t) 95% |
|---|---|---|---|---|---|---|---|---|---|
| HMC (reference) | 47.7% | 78.5% | 94.5% | 49.7% | 78.2% | 94.4% | 50.1% | 79.4% | 94.9% |
| VAE | 43.8% | 73.8% | 94.1% | 47.6% | 77.1% | 94.1% | 49.0% | 78.4% | 94.5% |
| Standard ABC-MCMC | 50.8% | 79.3% | 95.7% | 51.8% | 80.7% | 95.5% | 54.7% | 83.8% | 96.7% |
| Standard ABC + regression correction | 47.7% | 77.3% | 95.3% | 49.2% | 78.7% | 94.6% | 50.2% | 79.5% | 95.0% |
| Improved ABC-MCMC | 49.2% | 77.7% | 94.9% | 50.1% | 78.9% | 94.8% | 51.1% | 80.3% | 95.4% |

## shrinkage

| Method | Shrinkage slope | r² | Excess shrinkage (1 = none) | Posterior SD ÷ prior SD |
|---|---|---|---|---|
| HMC (reference) | 0.44 (0.37–0.50) | 0.42 | 0.97 (0.83–1.11) | 0.761 |
| VAE | 0.34 (0.28–0.39) | 0.32 | 0.96 (0.76–1.15) | 0.770 |
| Standard ABC, h = 1.5 | 0.31 (0.26–0.36) | 0.36 | 1.15 (0.95–1.37) | 0.832 |
| Standard ABC, h = 1.5, regression correction | 0.43 (0.37–0.49) | 0.41 | 0.95 (0.81–1.09) | 0.763 |
| Improved ABC, h = 0.5 | 0.41 (0.35–0.47) | 0.41 | 0.99 (0.84–1.14) | 0.772 |
| HMC, ten-day totals only | 0.43 (0.36–0.49) | 0.41 | 0.96 (0.81–1.10) | 0.766 |
| Improved ABC, h = 0.25 | 0.43 (0.36–0.49) | 0.42 | 0.97 (0.83–1.12) | 0.766 |
| Improved ABC, h = 1 | 0.37 (0.32–0.43) | 0.39 | 1.04 (0.87–1.21) | 0.793 |
| Standard ABC, h = 1 | 0.37 (0.31–0.42) | 0.39 | 1.07 (0.89–1.24) | 0.799 |
| Standard ABC, h = 2 | 0.26 (0.21–0.30) | 0.30 | 1.18 (0.94–1.42) | 0.860 |
| Standard ABC, h = 3 | 0.19 (0.15–0.23) | 0.21 | 1.10 (0.82–1.39) | 0.895 |

## distance

| Difference from HMC | α mean difference (posterior SD) | α SD ratio | β(t) mean difference | β(t) SD ratio | R(t) mean difference | R(t) SD ratio |
|---|---|---|---|---|---|---|
| VAE | 0.37 | 1.016 | 0.29 | 1.012 | 0.26 | 1.013 |
| Standard ABC, h = 1.5 | 0.38 | 1.072 | 0.34 | 1.102 | 0.52 | 1.241 |
| Standard ABC, h = 1.5, regression correction | 0.17 | 1.021 | 0.20 | 1.028 | 0.24 | 1.038 |
| Improved ABC, h = 0.5 | 0.14 | 1.014 | 0.18 | 1.022 | 0.23 | 1.053 |
| HMC, ten-day totals only | 0.13 | 1.003 | 0.17 | 1.012 | 0.21 | 1.024 |

## tolerance

| Setting | Acceptance rate | Converged | α mean difference | α SD ÷ HMC | α RMSE | β RMSE | R RMSE | Shrinkage slope | R coverage |
|---|---|---|---|---|---|---|---|---|---|
| Standard ABC, h = 3 | 51% | 256/256 | 0.63 | 1.155 | 0.0377 | 0.127 | 0.668 | 0.19 | 92.2% |
| Standard ABC, h = 2 | 35% | 253/256 | 0.49 | 1.102 | 0.0356 | 0.124 | 0.632 | 0.26 | 92.5% |
| Standard ABC, h = 1.5 | 18% | 248/256 | 0.38 | 1.072 | 0.0344 | 0.122 | 0.608 | 0.31 | 92.4% |
| Standard ABC, h = 1 | 3.1% | 156/256 | 0.25 | 1.041 | 0.0335 | 0.120 | 0.589 | 0.37 | 91.7% |
| Standard ABC, h = 3, regression correction | 51% | 256/256 | 0.22 | 1.047 | 0.0329 | 0.120 | 0.586 | 0.42 | 89.8% |
| Standard ABC, h = 2, regression correction | 35% | 253/256 | 0.19 | 1.031 | 0.0330 | 0.119 | 0.585 | 0.43 | 89.6% |
| Standard ABC, h = 1.5, regression correction | 18% | 248/256 | 0.17 | 1.021 | 0.0330 | 0.120 | 0.585 | 0.43 | 89.5% |
| Standard ABC, h = 1, regression correction | 3.1% | 156/256 | 0.15 | 1.007 | 0.0329 | 0.119 | 0.577 | 0.44 | 89.4% |
| Improved ABC, h = 1 | 36% | 244/256 | 0.22 | 1.042 | 0.0335 | 0.120 | 0.585 | 0.37 | 91.5% |
| Improved ABC, h = 0.5 | 25% | 241/256 | 0.14 | 1.014 | 0.0330 | 0.119 | 0.580 | 0.41 | 90.2% |
| Improved ABC, h = 0.25 | 21% | 181/256 | 0.13 | 1.003 | 0.0328 | 0.119 | 0.576 | 0.43 | 89.4% |
| HMC, ten-day totals only | – | 256/256 | 0.13 | 1.003 | 0.0329 | 0.119 | 0.578 | 0.43 | 89.4% |

## sampling

| Method | Passed | Passed, relaxed | Largest R̂ (median / worst) | ESS of the worst quantity | ESS of α | Acceptance rate (median) |
|---|---|---|---|---|---|---|
| HMC (reference) | 256/256 | 256/256 | 1.0039 / 1.007 | 2,051 (lowest 811) | 4,255 (lowest 885) | 99% |
| Standard ABC, h = 1.5 | 248/256 | 256/256 | 1.0033 / 1.018 | 2,864 (lowest 241) | 3,728 (lowest 519) | 18% |
| Standard ABC, h = 1 | 156/256 | 213/256 | 1.0058 / 1.281 | 743 (lowest 0) | 2,060 (lowest 23) | 3.1% |
| Improved ABC, h = 0.5 | 241/256 | 256/256 | 1.0033 / 1.019 | 2,397 (lowest 173) | 3,425 (lowest 432) | 25% |
| Improved ABC, h = 0.25 | 181/256 | 240/256 | 1.0050 / 1.127 | 1,037 (lowest 17) | 2,116 (lowest 44) | 21% |

## cost

|  | VAE | HMC | Standard ABC-MCMC | Improved ABC-MCMC |
|---|---|---|---|---|
| One inference (one core) | 47 ms | 12.6 s | 19.3 s | 39.5 s |
| Training | 43 minutes (4.0 hours for five seeds) | none | none | none |
| Simulations / evaluations | training: 430,000 simulations, 12.78 million likelihoods; inference: 0 | 560,000 gradients per outbreak | 2.16 million simulations per outbreak | 14.15 million simulations per outbreak |
| Effective samples of α per second | 84,246 (independent draws) | 338 | 193 | 87 |
| Time to reach ESS 400 for the worst quantity | – | 2.5 s | 2.7 s | 6.6 s |
| Peak memory | 609 MB | 7 MB | 88 MB | 88 MB |
| Outbreaks after which the VAE saves time | – | 207 (with five seeds: 1,145) | 135 (with five seeds: 746) | 66 (with five seeds: 364) |

## size

| Size of the outbreak | HMC (reference) | VAE | Standard ABC-MCMC | Standard ABC + regression correction | Improved ABC-MCMC |
|---|---|---|---|---|---|
| Small: α RMSE / R coverage | 0.0386 / 91% | 0.0410 / 90% | 0.0403 / 94% | 0.0392 / 91% | 0.0389 / 91% |
| Medium: α RMSE / R coverage | 0.0311 / 90% | 0.0346 / 89% | 0.0325 / 93% | 0.0306 / 90% | 0.0312 / 91% |
| Large: α RMSE / R coverage | 0.0273 / 87% | 0.0287 / 87% | 0.0294 / 91% | 0.0280 / 87% | 0.0279 / 88% |

## theory

| Tolerance h | Shrinkage slope | r² | Excess shrinkage | Posterior SD ÷ that at h=0 | 90% interval coverage | RMSE ÷ that at h=0 |
|---|---|---|---|---|---|---|
| 0 | 0.40 | 0.40 | 1.00 | 1.000 | 90.0% | 1.000 |
| 0.25 | 0.40 | 0.40 | 1.01 | 1.004 | 90.1% | 1.000 |
| 0.5 | 0.39 | 0.40 | 1.04 | 1.015 | 90.5% | 1.001 |
| 0.7 | 0.37 | 0.40 | 1.08 | 1.027 | 90.8% | 1.004 |
| 1 | 0.35 | 0.39 | 1.13 | 1.046 | 91.1% | 1.013 |
| 1.5 | 0.31 | 0.37 | 1.22 | 1.077 | 91.4% | 1.034 |
| 2 | 0.27 | 0.35 | 1.27 | 1.102 | 91.4% | 1.057 |
| 3 | 0.23 | 0.30 | 1.32 | 1.137 | 91.3% | 1.096 |

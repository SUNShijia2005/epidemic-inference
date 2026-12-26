# Inferring epidemic dynamics from case counts

How much can a sequence of case counts tell us about recovery and transmission? This project uses a variational autoencoder (VAE) to estimate a constant recovery rate α and a time-varying transmission rate β(t) in a susceptible–infected–recovered (SIR) model. The model takes case counts alone as input.

## What the model recovers

The default model smooths over abrupt changes in transmission. In the two simulated examples below, it overestimates β(t) near the ends of the sinusoidal curve and rounds off the sharp transitions in the step function. These examples illustrate where the estimates can miss the true trajectory.

![True and estimated transmission rates for sinusoidal and step-shaped trajectories using the default model](CURRENT/figures/04_beta_sine_step.png)

## Accuracy and uncertainty

I compared the default model with a variant that prioritizes recovery-rate accuracy. Both models were evaluated on the same 4,096 independent simulations.

| Metric | Default (wake) | α-priority variant |
| --- | ---: | ---: |
| Recovery rate α · RMSE | 0.033611 | 0.033197 |
| Transmission trajectory β(t) · RMSE | 0.124605 | 0.124780 |
| Coverage of 90% intervals for α | 88.45% | 88.87% |
| Pointwise coverage of 90% intervals for β(t) | 88.61% | 89.18% |

The variant reduced recovery-rate RMSE by 1.23%, but transmission RMSE rose by 0.14%. That increase exceeded the prespecified tolerance, so the wake model remains the default. For both models, the 90% intervals covered the true values slightly less often than intended.

## Comparison with HMC and ABC-MCMC

The results above use a simulator that takes two Euler steps per day. I later replaced it with a more accurate Runge–Kutta solver. The models above were little affected: on data from the new solver, their RMSE rose by about 1%. I also retrained the VAE from scratch with five random seeds. On 4,096 test outbreaks, the RMSE for α varied by 2.2% across the seeds, which is more than the 1.23% gap between the two models above.

I then compared the VAE with two sampling methods on 256 new simulated outbreaks. Every method uses the same model, priors, and case counts.

- **HMC** (Hamiltonian Monte Carlo) samples the exact posterior, so it serves as the reference.
- **ABC-MCMC** (approximate Bayesian computation) compares simulated and observed ten-day case totals instead of evaluating the likelihood. The adjusted version applies a regression correction to the same draws.

| Metric | HMC (reference) | VAE | ABC-MCMC | ABC-MCMC, adjusted |
| --- | ---: | ---: | ---: | ---: |
| Recovery rate α · RMSE | 0.0327 | 0.0352 | 0.0344 | 0.0330 |
| Transmission trajectory β(t) · RMSE | 0.118 | 0.119 | 0.122 | 0.120 |
| Coverage of 90% intervals for α | 89.1% | 88.7% | 90.2% | 88.7% |
| Pointwise coverage of 90% intervals for β(t) | 88.8% | 88.4% | 90.5% | 89.1% |
| Time per outbreak on one CPU core | 12.6 s | 0.05 s | 19.3 s | 19.3 s |

The VAE column shows the seed with the lowest validation loss. Across all five seeds, the RMSE for α ranged from 0.0352 to 0.0358. These outbreaks differ from those in the previous table, so the two tables cannot be compared directly.

Once trained, the VAE is by far the fastest method, but it is not the most accurate for α. Its RMSE for α was 7.6% higher than that of HMC (95% interval: 3.0% to 12.7%). For adjusted ABC-MCMC the difference was 0.9% (−0.9% to 3.0%). The differences in RMSE for β(t) were too small to rank the methods. Training took 43 minutes, so the VAE saves time over HMC only after about 200 outbreaks.

## Limitations

- **α is hard to estimate with every method.** When the true value of log α rises by 1, the HMC estimate rises by only 0.44 on average, and the VAE estimate by 0.34. If β(t) could change freely, every value of α could match the same incidence curve with a suitable β(t). The estimates therefore depend on the assumption that β(t) changes slowly. This is [a known property of the SIR model](results_brownian/identifiability_20261224/REPORT.md).
- **Wrong assumptions make the intervals misleading.** When the true reporting rate was half or twice the assumed 10%, the 90% intervals for α covered the true value only about half the time. A two-day latent period that the model ignores reduced the coverage for R(t) = β(t)/α to 60%, and a check of model fit did not reveal the problem.
- **All results use simulated outbreaks.** I have not applied the method to real data.

## Explore the results

- [Comparison with HMC and ABC-MCMC](results_brownian/abc_mcmc_20261225/REPORT.md) gives the full results, with figures for [recovery](results_brownian/abc_mcmc_20261225/figures/recovery.pdf), [shrinkage of α](results_brownian/abc_mcmc_20261225/figures/alpha_shrinkage.pdf), and [speed](results_brownian/abc_mcmc_20261225/figures/efficiency.pdf). The [report index](results_brownian/SUMMARY_20261224.md) lists the studies of the solver, the five seeds, and wrong model assumptions. These reports are in Chinese.
- [Recovery-rate comparison](CURRENT/figures/03_alpha_before_after.png) compares estimates of α against the simulated values.
- [Parameter estimates](CURRENT/figures/01_all_parameters.png) and [R(t) trajectories](CURRENT/figures/02_R_trajectories.png) show the α-priority variant. Here R(t) is defined as β(t)/α.
- [Source code](src/), [tests](tests/), and the [experiment index](CURRENT/EXPERIMENTS.md) document the implementation and experiments. Some research notes are in Chinese.
- [Figure and model records](CURRENT/models_and_figures.json) identify the source files for each figure.

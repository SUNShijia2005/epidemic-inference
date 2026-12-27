# Inferring epidemic dynamics from case counts

How much can a sequence of case counts tell us about recovery and transmission? This project uses a variational autoencoder (VAE) to estimate a constant recovery rate α and a time-varying transmission rate β(t) in a susceptible–infected–recovered (SIR) model. The model takes case counts alone as input. Later sections extend the approach to households and two age groups. All data are simulated.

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

I then built a second VAE. It works in two stages, unlike the one-stage VAE above. The first stage reads the case counts and proposes a posterior. The second stage checks this proposal against the SIR model at a few points and corrects it. Like the first VAE, it learns from simulated case counts alone and never sees the true parameter values during training.

I compared both VAEs with two sampling methods on 256 simulated outbreaks. Every method uses the same model, priors, and case counts.

- **HMC** (Hamiltonian Monte Carlo) samples the exact posterior, so it serves as the reference.
- **ABC-MCMC** (approximate Bayesian computation) compares simulated and observed ten-day case totals instead of evaluating the likelihood. The adjusted version applies a regression correction to the same draws.

| Metric | HMC (reference) | One-stage VAE | Two-stage VAE | ABC-MCMC | ABC-MCMC, adjusted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recovery rate α · RMSE | 0.0327 | 0.0352 | 0.0335 | 0.0344 | 0.0330 |
| Transmission trajectory β(t) · RMSE | 0.118 | 0.119 | 0.120 | 0.122 | 0.120 |
| Coverage of 90% intervals for α | 89.1% | 88.7% | 88.3% | 90.2% | 88.7% |
| Pointwise coverage of 90% intervals for β(t) | 88.8% | 88.4% | 87.5% | 90.5% | 89.1% |
| Time per outbreak on one CPU core | 12.1 s | 0.04 s | 0.08 s | 15.6 s | 15.6 s |

Each VAE column shows the seed with the lowest validation loss. Across five seeds, the RMSE for α ranged from 0.0352 to 0.0358 for the one-stage VAE and from 0.0333 to 0.0335 for the two-stage VAE. These outbreaks differ from those in the previous table, so the two tables cannot be compared directly.

The second VAE comes closer to HMC for α. Its RMSE was 2.6% higher than that of HMC (95% interval: 0.0% to 5.4%), compared with 7.6% (3.0% to 12.7%) for the one-stage VAE. For adjusted ABC-MCMC the difference was 0.9% (−0.9% to 3.0%). The differences in RMSE for β(t) were too small to rank the methods. Training the two-stage VAE takes about 9 minutes on one CPU core, so it saves time over HMC after about 47 outbreaks.

## Households and age groups

I extended the model to households of one to six people, and then to two age groups (children and adults). These extensions add unknowns, such as the chance of infection within a household and the susceptibility of children. The table shows how much uncertainty remains after the data are seen, as a share of the prior uncertainty. A value near 1 means that the data say almost nothing about that quantity.

| Simulated data | Recovery rate α | Infection within a household | Effect of household size | Susceptibility of children |
| --- | ---: | ---: | ---: | ---: |
| Case counts only | 0.74 | 0.96 | 0.99 | – |
| Counts + blood tests in 2,000 households at the end | 0.61 | 0.47 | 0.53 | – |
| Counts + PCR tests, 8 rounds of 250 households | 0.33 | 0.74 | 0.87 | – |
| Counts + both tests, 8 rounds of 250 households | 0.31 | 0.44 | 0.54 | – |
| Counts by age | 0.74 | 0.92 | 0.95 | 0.27 |
| Counts by age + both tests | 0.40 | 0.52 | 0.63 | 0.19 |

The first four rows use the household model without age groups. The last two rows add age groups and use different simulated outbreaks. Each row averages 32 outbreaks analyzed with HMC.

- **Case counts do not reveal transmission within households.** Weak and strong household transmission can produce the same case curve. Blood tests in households separate them, while PCR tests mainly inform α.
- **The ages of reported cases reveal the susceptibility of children.** They say little about how much the two age groups mix.
- **Ignoring age biases the effect of household size.** When data with age differences were analyzed without ages, the 90% intervals for this effect covered the true value only 66% of the time. Estimates of α were not affected.
- **The two-stage VAE agreed with HMC for five of the six kinds of data.** The root-mean-square difference between their posterior means was at most 0.14 posterior standard deviations. With counts by age alone, the difference for α was 0.37, above the limit of 0.2 that I had set in advance.
- **ABC-MCMC became less accurate once household tests were added.** It has to reduce the tests to a few summary numbers, and its RMSE was 16% to 35% higher than that of HMC. I did not run it for the model with age groups.

These studies assume that every test result is correct.

## Limitations

- **α is hard to estimate with every method.** When the true value of log α rises by 1, the HMC estimate rises by only 0.44 on average, and the estimates of the two VAEs by 0.34 and 0.35. If β(t) could change freely, every value of α could match the same incidence curve with a suitable β(t). The estimates therefore depend on the assumption that β(t) changes slowly. This is [a known property of the SIR model](results_brownian/identifiability_20261224/REPORT.md).
- **Wrong assumptions make the intervals misleading.** When the true reporting rate was half the assumed 10%, the 90% intervals of the two-stage VAE covered the true α only 48% of the time. A two-day latent period that the model ignores reduced the coverage for R(t) = β(t)/α to 58%, and a check of model fit did not reveal the problem.
- **The two-stage VAE fails when there are too many reported cases.** If their total is well above the assumed reporting rate times the population, its estimates are far off, and the one-stage VAE is more accurate. Check the total before using it.
- **All results use simulated outbreaks.** I have not applied the method to real data.

## Explore the results

- [Two-stage VAE](results_brownian/two_stage_final_20261226/REPORT.md) gives its full evaluation, with a figure on [interval coverage under wrong assumptions](results_brownian/two_stage_final_20261226/figures/coverage_when_wrong.pdf).
- [Comparison with HMC and ABC-MCMC](results_brownian/abc_mcmc_20261225/REPORT.md) covers the one-stage VAE, with figures for [recovery](results_brownian/abc_mcmc_20261225/figures/recovery.pdf), [shrinkage of α](results_brownian/abc_mcmc_20261225/figures/alpha_shrinkage.pdf), and [speed](results_brownian/abc_mcmc_20261225/figures/efficiency.pdf).
- Households: [what the data can reveal](results_household/identifiability_20261226/REPORT.md) and [comparison of the VAE, HMC, and ABC-MCMC](results_household/vae_20261226/REPORT.md).
- Two age groups: [what the data can reveal](results_age/identifiability_20261226/REPORT.md) and [comparison of the VAE and HMC](results_age/vae_20261226/REPORT.md).
- The [report index](results_brownian/SUMMARY_20261224.md) lists all studies since December 24, 2026. These reports are in Chinese.
- [Recovery-rate comparison](CURRENT/figures/03_alpha_before_after.png) compares estimates of α against the simulated values.
- [Parameter estimates](CURRENT/figures/01_all_parameters.png) and [R(t) trajectories](CURRENT/figures/02_R_trajectories.png) show the α-priority variant. Here R(t) is defined as β(t)/α.
- [Source code](src/), [tests](tests/), and the [experiment index](CURRENT/EXPERIMENTS.md) document the implementation and experiments. Some research notes are in Chinese.
- [Figure and model records](CURRENT/models_and_figures.json) identify the source files for each figure.

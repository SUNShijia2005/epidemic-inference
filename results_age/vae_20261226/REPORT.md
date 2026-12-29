# Households and age: comparison of the VAE with HMC

2026-12-26. The protocol is in `../PROTOCOL.md` (written before the main runs). For which parameters can be estimated, see `../identifiability_20261226/REPORT.md`. All data are simulated; ABC-MCMC was not run.

## Conclusion

1. **With household tests (GD), the VAE is nearly the same as HMC.** The posterior means differ by 0.10–0.14 HMC standard deviations; the criterion set in advance was less than 0.2.
2. **With case counts by age alone (G), the VAE misses the criterion.** α differs by 0.37 standard deviations, all other quantities by less than 0.2. The network was not changed after the results were seen.
3. **The correction in the second stage still matters a lot.** With the first stage alone, every quantity in GD is off by 0.4–1.0 standard deviations.
4. **The VAE takes 0.9 seconds per outbreak, HMC about 54 seconds.** But one training run takes about 2.6 hours, so it pays off only beyond about 175 outbreaks.

## VAE vs HMC: how far apart

32 simulated outbreaks; difference of the posterior means from HMC, in units of the HMC posterior standard deviation (RMS).

| Data | Method | α | SAR | ψ | ε | q | βc(t) |
|---|---|---:|---:|---:|---:|---:|---:|
| G case counts by age | **VAE** | **0.37** | 0.12 | 0.09 | 0.12 | 0.18 | 0.17 |
| | First stage only | 0.49 | 0.19 | 0.15 | 0.43 | 0.42 | 0.29 |
| GD plus PCR and blood tests | **VAE** | 0.14 | 0.11 | 0.10 | 0.12 | 0.12 | 0.13 |
| | First stage only | 0.54 | 0.97 | 0.93 | 0.71 | 0.86 | 0.45 |

The posterior standard deviations are 0.94–1.02 times (G) and 0.99–1.06 times (GD) those of HMC, all within 0.9–1.1. The sampling error of HMC itself is about 0.01.

Figure (PDF): [comparison of the posterior means](figures/agreement.pdf)

## Where α differs

- 32 outbreaks: the median is 0.17, 3 exceed 0.5, the largest is 1.3.
- A further look after the results (not in the protocol): in the half of the outbreaks with more infections (more than 86% of the people infected) the difference is 0.48, in the other half 0.20. When almost everybody is infected, working back to the transmission rate is very unstable; the original model has the same weakness when the total case count is very large.
- How much it matters: under the HMC posterior, this difference makes the RMSE of α about 8% larger on average (only about 1% for GD).

## Outbreaks from the stochastic simulation

32 outbreaks from the stochastic simulation of individuals:

| Data | α | SAR | ψ | ε | q | βc(t) |
|---|---:|---:|---:|---:|---:|---:|
| G | **0.36** | 0.16 | 0.13 | 0.17 | **0.27** | 0.18 |
| GD | 0.18 | 0.10 | 0.11 | 0.18 | 0.17 | 0.16 |

GD still meets the criterion. For G, α and q exceed it.

## Distance from the truth

1,024 new outbreaks (seed 1800400), with the safeguard always on:

| Data | | α | SAR | ψ | ε | q | βc(t) |
|---|---|---:|---:|---:|---:|---:|---:|
| G | RMSE ÷ prior standard deviation | 0.71 | 0.90 | 0.95 | 0.87 | 0.26 | 0.53 |
| | 90% interval coverage | 88% | 89% | 90% | 89% | 87% | 91% |
| GD | RMSE ÷ prior standard deviation | 0.35 | 0.47 | 0.58 | 0.78 | 0.15 | 0.39 |
| | 90% interval coverage | 91% | 93% | 92% | 89% | 90% | 90% |

The safeguard (go back if the ELBO after the correction is lower by more than 1) was triggered 4 times for G and 1 time for GD.

## Training again with other seeds

GD was trained two more times. On the same 32 outbreaks the difference from HMC hardly changes and always meets the criterion:

| Seed | α | SAR | ψ | ε | q | βc(t) |
|---|---:|---:|---:|---:|---:|---:|
| 4201 (main result) | 0.14 | 0.11 | 0.10 | 0.12 | 0.12 | 0.13 |
| 4202 | 0.12 | 0.05 | 0.04 | 0.12 | 0.12 | 0.12 |
| 4203 | 0.12 | 0.06 | 0.06 | 0.14 | 0.15 | 0.12 |

The ratio of the posterior standard deviations is 0.99–1.06. The main result always uses the first seed; none was picked.

G was trained only once, as planned, so it is not known whether the deviation of α appears in every training run.

## Time

Two CPU cores, no GPU, mean of 8 outbreaks, no other program running during the timing.

| | G | GD |
|---|---:|---:|
| VAE (4,000 draws) | 0.94 s | 0.86 s |
| HMC (including the search for coordinates) | 54 s | 53 s |
| VAE training (one core) | 2.6 hours | 2.5 hours |
| Outbreaks after which the VAE saves time | 175 | 175 |

It is slower than for the household model because the number of states goes from 83 to 267, the second stage checks 11 points instead of 7, and working back to the transmission rate day by day means solving larger equations.

## Limitations

- With case counts by age alone and almost everybody infected, α has to be checked with HMC.
- Each kind of data needs its own trained network. A different number of households or different test dates also require new training.
- Training and testing use the same prior. If the model does not match reality, the VAE and HMC will both be wrong.
- For the simplifications of the model, see `../identifiability_20261226/REPORT.md`.

## Checks

- VAE density computed in both directions; gradients agree with finite differences (`tests/check_age.py`).
- HMC was checked against slice sampling, which needs no gradients (`../identifiability_20261226/check_hmc.txt`).
- Training uses only simulated case counts, ages, and household tests: no parameter labels, no HMC, no calibration, no weighting at inference.
- The computer restarted once during training. Training then continued from the saved state, and the repeated epochs were identical to those before, digit by digit (see `../PROTOCOL.md`).
- The comparison with HMC, the coverage, and the times were computed again with separate code, and all agree. The example with the same total infections and different q and ε was also computed again with a separately written solver, with the same result.

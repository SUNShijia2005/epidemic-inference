# Household model: comparison of the VAE, HMC, and ABC-MCMC

2026-12-26. The protocol is in `PROTOCOL.md` (written before the main runs), the methods are in `METHODS.md`, all numbers in `results.json`.

## Conclusion

1. **VAE and HMC are nearly the same.** All four kinds of data meet the criteria set in advance: the posterior means differ by less than 0.2 standard deviations and the posterior widths by less than 10%.
2. **ABC-MCMC is accurate enough only with case counts alone.** Once household tests are added, its error is 16%–35% larger than that of HMC.
3. **VAE inference is about 150 times faster.** 0.12 s per outbreak, against 18 s for HMC and 17–38 s for ABC. One training run takes 16–17 minutes.
4. **The correction in the second stage is the key.** With blood tests, the network of the first stage alone is off by more than 1 standard deviation for SAR and ψ.

## VAE vs HMC: how far apart

32 simulated outbreaks. The table shows the difference of the posterior means from HMC, in units of the HMC posterior standard deviation (RMS). The criterion set in advance is less than 0.2.

| Data | Method | α | SAR | ψ | βc(t) |
|---|---|---:|---:|---:|---:|
| A case counts only | **VAE** | 0.14 | 0.08 | 0.04 | 0.09 |
| | ABC-MCMC | 0.14 | 0.08 | 0.06 | 0.16 |
| | VAE first stage only | 0.21 | 0.12 | 0.07 | 0.14 |
| B + blood tests at the end | **VAE** | 0.14 | 0.07 | 0.05 | 0.11 |
| | VAE first stage only | 0.22 | 1.26 | 1.29 | 0.21 |
| C + PCR tests, 8 rounds | **VAE** | 0.10 | 0.10 | 0.07 | 0.10 |
| | VAE first stage only | 0.37 | 0.56 | 0.33 | 0.38 |
| D + PCR and blood tests, 8 rounds | **VAE** | 0.09 | 0.05 | 0.06 | 0.06 |
| | ABC-MCMC | 0.40 | 0.48 | 0.79 | 0.73 |
| | VAE first stage only | 0.38 | 1.64 | 1.56 | 0.34 |

HMC itself has a sampling error of about 0.01–0.02. The posterior standard deviations of the VAE are 0.95–1.06 times those of HMC; for ABC under D they are 1.15–1.32 times, i.e. too wide.

Figure (PDF): [distance from HMC](figures/distances.pdf)

Figure (PDF): [comparison of the posterior means](figures/agreement.pdf)

## Distance from the truth

For D, RMSE of the posterior mean ÷ prior standard deviation:

| Method | α | SAR | ψ | βc(t) |
|---|---:|---:|---:|---:|
| HMC | 0.247 | 0.358 | 0.489 | 0.316 |
| VAE | 0.246 | 0.357 | 0.489 | 0.316 |
| ABC-MCMC | 0.287 | 0.424 | 0.663 | 0.407 |

32 outbreaks are too few, so the VAE is also compared with the exact posterior on 256 new outbreaks (computed by importance sampling and used only as a reference answer; the reference is reliable enough for 221–250 of them):

| Data | RMSE of the VAE ÷ RMSE of the exact posterior: α | SAR | ψ | βc(t) |
|---|---:|---:|---:|---:|
| A | 1.027 | 1.005 | 0.997 | 1.013 |
| B | 1.028 | 0.998 | 1.011 | 1.015 |
| C | 1.013 | 0.998 | 1.000 | 1.007 |
| D | 1.013 | 0.997 | 1.003 | 1.015 |

So the VAE is at most 3% worse than the exact posterior. On these 256 outbreaks the 90% intervals have a coverage of 87%–93%.

## Outbreaks from the stochastic simulation

On the 32 outbreaks from the stochastic simulation of individuals, the VAE differs from HMC by 0.07–0.19 standard deviations, still within the criterion. The worst is an outbreak with a true SAR as high as 0.69: under D, the SAR of the VAE is 0.87 standard deviations below HMC. Such parameters are very rare in the training data.

## Training again with other seeds

A and D were each trained two more times. On the same 32 outbreaks the difference from HMC hardly changes:

| Data | α | SAR | ψ | βc(t) |
|---|---:|---:|---:|---:|
| A, three seeds | 0.14–0.14 | 0.08–0.08 | 0.04–0.05 | 0.09–0.10 |
| D, three seeds | 0.09–0.12 | 0.05–0.09 | 0.05–0.09 | 0.05–0.07 |

The ratios of the posterior standard deviations lie within 0.95–1.05.

## Time

Two CPU cores, no GPU.

| | Per outbreak | Beforehand |
|---|---:|---:|
| VAE (4,000 draws) | 0.12 s | training, 16–17 minutes |
| HMC | 18 s | none |
| ABC-MCMC, A | 17 s | none |
| ABC-MCMC, D | 38 s | training the summary network, about 1 minute |

Beyond about 53–60 outbreaks, the VAE saves time over HMC even with its training included.

## Why ABC is worse under D

ABC first has to reduce the household tests to a few numbers and then compares how similar they are. Here they are reduced to 3 numbers (for α, SAR, ψ). This loses part of the information, especially about βc(t), and the tolerance makes the posterior a little wider still. Better summaries might help; this was not tried here.

**The tolerance is not the problem.** One more trial outside the protocol: half the tolerance (h = 0.25) and twice the number of simulations. The distance of the posterior means from HMC did not change (0.41, 0.48, 0.76, 0.73), and the widths fell from 1.15–1.32 times to 1.07–1.27 times, but only 1/32 converged and the time per outbreak more than doubled. So the main loss comes from the summaries.

Convergence is a problem too. With the present number of steps and the criteria for HMC (R-hat < 1.01, ESS ≥ 400), ABC passes for only 8/32 outbreaks under A and 19/32 under D. With R-hat < 1.05 and ESS ≥ 100, it is 25/32 and 26/32. Restricted to the outbreaks that pass, the conclusions do not change. Twice the steps would raise the pass rate but also double the time.

## A rare failure and a safeguard

When the same method was used on the original model, the second stage made 1 of 4,096 outbreaks worse (see `results_brownian/two_stage_vae_20261226/REPORT.md`). The networks for each kind of data were therefore checked on another 2,048 new household outbreaks:

- B and D have no such case; under A, the ELBO is lower by more than 1 after the correction for 26 outbreaks (1.3%), mostly only slightly; under C this happens for 2 outbreaks, for 1 of them by a huge amount.
- None of the 32 outbreaks compared with HMC above is affected, so the main results do not change.

A rule was added (`guarded`): the ELBO before and after the correction is estimated from the observed data, and if it is lower by more than 1 after the correction, the answer from before is kept. It hardly affects the overall error and only prevents large errors in single outbreaks. It should be on from now on. The rule was added after the main comparison; none of the main results above use it.

## Limitations

- VAE results are this good only when the model is right. If real data do not match the model, the VAE and HMC will both be wrong.
- Training and testing use the same prior. With very extreme parameters (the example with SAR = 0.69 above) the VAE gets worse.
- Each kind of data needs its own trained network. A different number of households or different test dates also require new training.
- The second stage needs the likelihood at inference, so this approach cannot be used directly for models without a likelihood.
- For the simplifications of the household model, see `../identifiability_20261226/REPORT.md`.

## How it was checked

- VAE density computed in both directions, difference 10⁻¹³; gradients agree with finite differences (`tests/check_household_vae.py`).
- ABC simulator agrees with a separately written Python program: means, standard deviations, and correlations of the 15 summaries, for 6 outbreaks with 40,000 simulations each (`tests/check_household_abc.py`). So its weaker results under D are not a bug.
- HMC was checked against slice sampling, which needs no gradients: on one outbreak for each of the four kinds of data, the posterior means and standard deviations agree, the latter within 2% (`check_hmc.txt`).
- All networks were trained on simulated data only; the training code reads neither true parameters nor HMC results.
- The 32 test outbreaks were given to the VAE and ABC for the first time only after the protocol had been written.
- The first training of B and C stopped with an error: some statistics are constant (blood tests, for example, do not show who is infectious), which led to a division by zero. This was fixed and the training repeated. The change does not affect A and D.

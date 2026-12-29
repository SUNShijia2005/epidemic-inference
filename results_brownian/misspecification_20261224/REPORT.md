# Can the results be trusted when the model is wrong

2026-12-24. The protocol and the three categories of results were written before the runs (`protocol.json`). 512 outbreaks per case, seed 1630001, one assumption changed at a time, model weights fixed. The main model is seed 913.

## Conclusion

1. **A wrong overall scale is the worst error.** If the reporting rate or the population is off by a factor of two, only about half of the 90% intervals of α cover the truth, and only 33%–47% for R(t). When the reporting rate or the population is too low, the estimates of α are almost uncorrelated with the truth. Halving the population has almost the same effect as halving the reporting rate, because the total case count depends mainly on their product.
2. **Some errors cannot be seen in the case counts, and these need the most care.** With a latent period of 2 days, the 90% intervals of R(t) cover only 60%, but the check raises an alarm for only 5% of the outbreaks, while the false alarm rate under the correct model is already 7%. A mean delay of 7 days behaves the same way (coverage 76%, alarms 4%). The reason is the same as for α being hard to estimate: as derived before, any positive curve of new infections (as long as the cumulative infections stay below S₀) can be produced exactly by some β(t), so the SIR model fits curves with a latent period or a delay well too, and β(t) absorbs the whole error.
3. **Some errors do almost no harm:** a mean delay of 3 days, less noise, fewer reports on weekends, a stochastic SIR.
4. **Jumps of β make the intervals too narrow.** After a sudden fall or rise, the coverage for β and R is about 70%, because the prior assumes that β changes only a little each day.
5. **The fault lies mainly with the model, not with the VAE.** Exact inference (HMC) with the same wrong assumptions gives the same biased results. The exception is a reporting rate of 20%: here the VAE also differs more from HMC (α by 1.2 posterior standard deviations), and the coverage ranges from 53% to 76% over the five seeds, which shows that the data lie outside the training range.

## Main table (main model)

| True situation | α bias | α RMSE ratio | α coverage | β RMSE ratio | β coverage | R coverage | Alarm raised | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Model correct | -0.001 | 1.00 | 88% | 1.00 | 89% | 89% | 7% | usable |
| Reporting rate is really 5% | +0.054 | 2.33 | 47% | 1.54 | 62% | 33% | 25% | not reliable |
| Reporting rate is really 20% | -0.040 | 1.71 | 53% | 1.89 | 63% | 40% | 74% | not reliable |
| Mean reporting delay 3 days | -0.001 | 0.99 | 88% | 1.01 | 86% | 86% | 6% | usable |
| Mean reporting delay 7 days | -0.004 | 1.02 | 87% | 1.14 | 77% | 76% | 4% | affected |
| More noise (κ=3) | +0.001 | 1.05 | 86% | 1.02 | 87% | 83% | 72% | affected |
| Less noise (κ=30) | -0.002 | 0.99 | 88% | 0.98 | 90% | 91% | 27% | usable |
| 5 initial infections | +0.004 | 1.05 | 86% | 0.99 | 83% | 80% | 7% | affected |
| 100 initial infections | -0.004 | 1.03 | 87% | 1.10 | 80% | 81% | 34% | affected |
| Population is really 50,000 | +0.055 | 2.37 | 47% | 1.53 | 60% | 35% | 24% | not reliable |
| Population is really 200,000 | -0.036 | 1.64 | 57% | 1.94 | 62% | 47% | 71% | not reliable |
| Fewer reports on weekends | -0.001 | 1.00 | 88% | 1.00 | 89% | 89% | 72% | usable |
| Latent period of 2 days | -0.003 | 1.08 | 84% | 1.09 | 67% | 60% | 5% | not reliable |
| Stochastic SIR | +0.000 | 1.02 | 88% | 1.02 | 87% | 86% | 7% | usable |
| β falls suddenly | +0.019 | 1.24 | 79% | 1.16 | 71% | 71% | 10% | not reliable |
| β rises suddenly | -0.004 | 1.10 | 84% | 2.81 | 71% | 70% | 15% | not reliable |

Ratios are relative to the correct model. Three categories, set in advance: "usable" if the 90% coverage for α, β, and R is at least 85% for each; "not reliable" if any of them is below 75%; "affected" otherwise. Figure: `coverage_when_wrong.pdf`; the light horizontal lines show the range over the five seeds.

## Is the model at fault or the VAE

8 cases with the first 24 outbreaks each; HMC converged for all (largest Rhat 1.0071). The unit is the HMC posterior standard deviation; normally the distance of HMC from the truth is about 1.

| True situation | α: VAE from HMC | α: HMC from truth | β: VAE from HMC | β: HMC from truth | β: HMC coverage |
|---|---:|---:|---:|---:|---:|
| Model correct | 0.32 | 0.95 | 0.28 | 1.00 | 91% |
| Reporting rate is really 20% | 1.22 | 3.50 | 0.98 | 1.96 | 61% |
| Mean reporting delay 7 days | 0.30 | 1.09 | 0.24 | 1.56 | 78% |
| More noise (κ=3) | 0.35 | 1.18 | 0.34 | 1.12 | 88% |
| 100 initial infections | 0.58 | 0.78 | 0.40 | 1.51 | 81% |
| Fewer reports on weekends | 0.34 | 0.97 | 0.26 | 1.00 | 92% |
| Latent period of 2 days | 0.39 | 0.99 | 0.29 | 2.33 | 64% |
| β falls suddenly | 0.44 | 1.09 | 0.36 | 1.20 | 71% |

With only 24 outbreaks per case, this table shows the general direction only.

## Can the problem be found from the case counts alone

Posterior predictive checks look at three quantities: the dispersion, the correlation of the residuals of neighboring days, and the weekday pattern.
- Found fairly well (alarms for 71%–74%): reporting rate 20%, population 200,000, more noise, fewer reports on weekends.
- Not found (alarms for 4%–15%): delay, latent period, stochasticity, jumps of β, too few initial infections.
- An alarm does not mean harm: fewer reports on weekends often raise an alarm but hardly affect the estimates.

## What this means for real data

- The reporting rate and the population need outside evidence and cannot simply be assumed.
- Diseases with a clear latent period need an SEIR model; a good fit does not show that the model is right.
- A good fit does not prove that α or R(t) is right.

## Limitations

- Only one wrong assumption at a time was tested, not several together.
- The sizes of the errors were my choice; the conclusions hold only for these sizes.
- With a delay, the truth refers to the date of infection, so the error includes the shift in time.

## Reproduce

```
python src/evaluate_misspecification.py protocol
# Run src/joint_hmc_rk4.cpp: 1000 1500 1630101 0.25
python src/evaluate_misspecification.py evaluate
python src/plot_misspecification.py
```

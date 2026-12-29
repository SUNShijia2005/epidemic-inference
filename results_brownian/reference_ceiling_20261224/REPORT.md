# How much of the error of α comes from the data and how much from the VAE

2026-12-24. 256 newly simulated outbreaks, HMC against two frozen VAEs. No training, no calibration, no replacement of the default model.

## Conclusion

**α is hard to estimate mainly because the case data carry limited information.** Even with an almost exact posterior (HMC), the expected RMSE of α could be only **7.2%** lower than with the default wake model (95% interval 5.8%–8.8%). The upper end is below the 10% set in advance, so by the protocol the verdict is that information is the main limit, and the encoder is not tuned further for α.

The VAE does add an error of its own: it shrinks more than HMC (regression slope 0.31, against 0.45 for HMC). But HMC itself reaches only 0.45, far from 1.

## Main results

| Quantity | Default wake | α-priority |
|---|---:|---:|
| α expected RMSE, possible reduction | 7.2% (5.8%–8.8%) | 5.9% (4.6%–7.3%) |
| β(t) expected RMSE, possible reduction | 4.0% (2.8%–5.4%) | 4.1% (3.0%–5.5%) |
| α 90% interval width, median VAE / HMC | 1.04 | 1.05 |

How it is computed: V is the mean HMC posterior variance, D the mean squared difference between the posterior means of the VAE and HMC, possible reduction = 1 − sqrt(V / (V + D)). Intervals from a bootstrap over whole outbreaks, 5000 times.

## Comparison with the truth (same 256 outbreaks)

| Method | α RMSE | α correlation | α slope | α 90% coverage | β(t) RMSE | β(t) daily 90% coverage |
|---|---:|---:|---:|---:|---:|---:|
| Prior mean only | 0.0360 | — | 0 | — | — | — |
| HMC | 0.0285 | 0.617 | 0.449 | 91.0% | 0.1214 | 91.1% |
| Default wake | 0.0291 | 0.585 | 0.312 | 91.8% | 0.1325 | 90.0% |
| α-priority | 0.0289 | 0.593 | 0.348 | 93.0% | 0.1327 | 90.5% |

- In this batch, the 95% interval of the difference in the RMSE of α (wake minus HMC) contains 0: −0.0009 to 0.0022.
- β(t) RMSE difference excludes 0: 0.0036 to 0.0199, HMC is better.
- The true α of these outbreaks happen to be more concentrated than the prior (standard deviation 0.036, prior 0.041), so every method has a lower RMSE than on the 4,096 confirmation outbreaks, and the RMSE of the two batches cannot be compared directly.

## Groups (descriptive only)

| Default wake | Outbreaks | Remaining HMC error / prior standard deviation | Possible reduction for α |
|---|---:|---:|---:|
| Few cases in total | 86 | 0.86 | 4.4% |
| Medium total | 85 | 0.71 | 8.9% |
| Many cases in total | 85 | 0.64 | 9.9% |
| Peak on days 1–40 | 119 | 0.71 | 6.8% |
| Peak on days 41–80 | 112 | 0.75 | 8.2% |
| Peak on days 81–120 | 25 | 0.86 | 5.2% |

The more cases, the more information about α in the data, and the more of it the VAE leaves unused.

## Is the reference reliable

- All 256 outbreaks converged: largest R-hat 1.0031, smallest bulk ESS 2861, smallest tail ESS 3519, no divergences. None was run again or removed.
- The convergence results were stored before the true values were read.
- The sampler `src/joint_hmc.cpp` is a C++ version of the reference program of 2026-10-12. On the original 32 outbreaks, the posterior mean of α differs from the old results by at most 0.03 posterior standard deviations.
- The main numbers were computed again from the raw draws with separate code, with the same result.

## Limitations

- This holds only for this model and prior: the simulation, HMC, and the VAE share the SIR model with 2 Euler steps per day, and the reporting rate, the dispersion, the population, and the initial infections are known.
- This is an average result under the current prior; it does not show that α is mathematically non-identifiable.
- The threshold of 10% was set by hand before the run.

## Reproduce

Run from the project root. Platforms with another random number implementation give draws that are statistically the same but not identical digit by digit.

```sh
python src/reference_ceiling.py prepare
g++ -O3 -march=native -fopenmp-simd -std=c++17 -fno-math-errno src/joint_hmc.cpp -o /tmp/joint_hmc
mkdir -p /tmp/ceiling/out
/tmp/joint_hmc /tmp/ceiling/in.bin /tmp/ceiling/out 0 256 1500 3000 1560101 0.25
python src/reference_ceiling.py evaluate
python src/plot_reference_ceiling.py
```

The raw HMC draws (about 1.5 GB) were not kept. `protocol.json` was written before the data were generated.

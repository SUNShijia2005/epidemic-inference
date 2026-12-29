# Five independent training runs with the new solver

2026-12-24. The protocol was written before training (`protocol.json`). The test set of 4,096 outbreaks, seed 1600001, was generated only after the hashes of all five sets of weights had been stored.

## Conclusion

1. **The random seed alone changes the RMSE of α by 2.2%, more than the earlier gain of 1.23% from α-priority.** That one pair of weights therefore does not show that α-priority is the better training method. The comparison is indirect: those two sets of weights continued from the same starting point, while the five seeds here were trained from scratch.
2. **New models trained from scratch are no worse than the old one.** The main model (seed 913) has an RMSE lower than the old wake by 2.1% for α and 1.2% for β; both meet the non-inferiority criterion set in advance.
3. **All five models fall slightly short of exact inference, and in the same place.** The RMSE of α could fall by another 6.7%–9.0%. For the average of the five models it is still 7.8%, so most of the gap is shared by all five runs and comes from the same architecture, objective, and amount of training, not from random error.
4. 90% interval coverage lies between 87.7% and 89.0%, slightly below 90%.

## Test results (4,096 outbreaks)

| Model | α RMSE | α correlation | α slope | α coverage | β RMSE | β coverage | R RMSE | R coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 911 | 0.03428 | 0.562 | 0.298 | 88.6% | 0.1259 | 88.9% | 0.623 | 88.9% |
| 912 | 0.03410 | 0.568 | 0.307 | 88.4% | 0.1255 | 88.9% | 0.621 | 89.0% |
| **913 (main model)** | 0.03387 | 0.576 | 0.332 | 88.5% | 0.1259 | 88.9% | 0.621 | 89.0% |
| 914 | 0.03458 | 0.552 | 0.286 | 87.7% | 0.1264 | 88.8% | 0.628 | 88.8% |
| 915 | 0.03464 | 0.550 | 0.282 | 88.3% | 0.1262 | 88.7% | 0.623 | 88.9% |
| Old wake | 0.03458 | 0.560 | 0.285 | 88.1% | 0.1274 | 87.9% | 0.633 | 88.3% |

The prior mean alone gives an RMSE of 0.0414 for α. The main model was chosen by the lowest validation bound (325.303), without looking at the test set.
α RMSE has a standard deviation of 0.00032 (0.94%) over the five seeds; for β it is 0.00035 (0.27%).

**Ratio of RMSE, main model to old wake** (paired bootstrap, 95% interval): α 0.979 (0.973–0.985), β 0.988 (0.981–0.996). The criterion is an upper end below 1.01.
Note: the old wake model was trained with the old solver and is tested here on data from the new solver, so the difference includes the effect of the solver and is not all due to the training method.

## Comparison with HMC (256 outbreaks, seed 1610001)

All converged: largest Rhat 1.0073, smallest bulk ESS 811, no divergences.

| Model | Possible reduction of α RMSE | 95% interval | Possible reduction of β RMSE | 95% interval |
|---|---:|---|---:|---|
| 911 | 7.8% | 5.9–10.2 | 3.3% | 2.4–4.3 |
| 912 | 7.6% | 5.7–10.0 | 3.0% | 2.2–4.0 |
| 913 | 6.7% | 5.1–8.6 | 2.7% | 2.0–3.5 |
| 914 | 8.7% | 6.7–11.3 | 3.6% | 2.6–4.7 |
| 915 | 9.0% | 6.8–11.9 | 3.2% | 2.5–4.1 |
| Average of the five (exploratory) | 7.8% | 5.8–10.2 | 3.0% | 2.2–4.0 |
| Old wake | 9.3% | 7.0–12.3 | 4.7% | 3.3–6.3 |

HMC itself has an α slope of only 0.42 and a correlation of 0.63. The shrinkage of the estimates toward the prior therefore comes mainly from the limited information in the data; the VAE adds some more (slope 0.27–0.32).
VAE minus HMC is negatively correlated with the HMC estimate (−0.58), which also shows that the VAE shrinks more than HMC. A later decomposition showed that this is because the VAE extracts less information about α, not because of excess shrinkage (see section 5 of `../abc_mcmc_20261225/REPORT.md`).

## How much better would it be if α were known (exploratory, not in the protocol)

Computed from the same HMC draws: the expected RMSE falls by another 12.8% (11.2–14.9) for β(t) but only by 4.2% (3.3–5.4) for R(t).
So an inaccurate α matters for β(t) but hardly for the reproduction number R(t).

## Problems during the run

In the first evaluation, the summary code kept all sorted draws, memory grew to 3–5 GB, the system killed the worker process, and the main program kept waiting. No test results had been produced at that time.
The fix changed one line in `rk4_posterior.py` (added `.clone()`). On 64 outbreaks the output before and after the fix is identical digit by digit; the run was then completed with the same protocol and the same seeds.

## Reproduce

```
python src/evaluate_rk4_vae.py protocol
python src/train_rk4_vae.py scratch --seed 911 --out seed911 --elbo-epochs 300 --wake-epochs 120   # 912–915 likewise
# Compile and run src/joint_hmc_rk4.cpp: 1000 1500 1610101 0.25
python src/evaluate_rk4_vae.py evaluate
python src/value_of_knowing_alpha.py && python src/plot_rk4_vae.py
```

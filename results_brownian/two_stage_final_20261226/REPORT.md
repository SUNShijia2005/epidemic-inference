# Main evaluation of the two-stage VAE

2026-12-26. The protocol is in `PROTOCOL.md`, written before the runs. The model, the priors, and the test data are unchanged, and still only the daily case counts are used.

## Conclusion

1. **The five seeds are almost identical.** On 4,096 new outbreaks, the RMSE of α is 0.0326–0.0327. The five seeds of the old VAE have 0.0338–0.0345.
2. **It is closer to HMC.** On 256 outbreaks, the RMSE of α is 2.6% larger than with HMC (95% interval 0.0%–5.4%); for the old VAE it is 7.6% larger.
3. **It cannot be ranked against ABC-MCMC.** The RMSE of α is 1.02 times that of ABC with regression adjustment (0.99–1.05) and 1.02 times that of factorized ABC (0.99–1.04).
4. **R(t) intervals are too narrow.** The 90% intervals cover only 87%, against 89% for the old VAE. The intervals of R(t) are 10% narrower than with HMC.
5. **The safeguard must be on.** In all five networks, the second stage makes 1 outbreak worse. Without the safeguard the RMSE of β(t) is 0.127–0.138, with it 0.120.
6. **When the case counts are far outside the range of the model, it is worse than the old VAE.** See the section on wrong models below.
7. **Speed:** 0.08 s per outbreak, against 12.1 s for HMC, 15.6 s for standard ABC, and 31.4 s for factorized ABC. Training takes about 9 minutes on one core, and beyond about 47 outbreaks the total time is less than with HMC.

## 4,096 new outbreaks (seed 1600005)

| | α RMSE | β(t) RMSE | R(t) RMSE | α coverage | β(t) coverage | R(t) coverage |
|---|---:|---:|---:|---:|---:|---:|
| Two-stage, seed 3101 | 0.0327 | 0.1198 | 0.594 | 88.5% | 88.5% | 87.0% |
| Two-stage, seed 3102 | 0.0327 | 0.1197 | 0.592 | 88.5% | 88.4% | 86.8% |
| Two-stage, seed 3103 (main) | 0.0327 | 0.1197 | 0.590 | 88.5% | 88.5% | 87.1% |
| Two-stage, seed 3104 | 0.0327 | 0.1201 | 0.594 | 88.4% | 88.3% | 86.9% |
| Two-stage, seed 3105 | 0.0326 | 0.1196 | 0.591 | 88.2% | 88.3% | 87.1% |
| Old VAE, seed 913 | 0.0338 | 0.1220 | 0.612 | 88.0% | 89.0% | 88.9% |

The RMSE of the main model is lower than that of the old VAE: α 3.3% (2.5%–4.2%), β(t) 1.9% (0.9%–2.9%), R(t) 3.7% (2.0%–5.7%).

## 256 outbreaks for comparison (the same outbreaks as for HMC and ABC-MCMC)

| | α RMSE | larger than HMC by | β(t) RMSE | R(t) RMSE | α / β(t) / R(t) coverage |
|---|---:|---:|---:|---:|---|
| HMC | 0.0327 | | 0.118 | 0.565 | 89.1% / 88.8% / 89.5% |
| Two-stage VAE | 0.0335 | 2.6% | 0.120 | 0.575 | 88.3% / 87.5% / 87.0% |
| Old VAE | 0.0352 | 7.6% | 0.119 | 0.581 | 88.7% / 88.4% / 88.9% |
| Standard ABC | 0.0344 | 5.3% | 0.122 | 0.608 | 90.2% / 90.5% / 92.4% |
| Standard ABC with regression adjustment | 0.0330 | 0.9% | 0.120 | 0.585 | 88.7% / 89.1% / 89.5% |
| Factorized ABC | 0.0330 | 1.0% | 0.119 | 0.580 | 90.2% / 89.3% / 90.2% |

- **Both stages help.** Error of α that exact inference would still remove: old VAE 6.7%–8.9%, first stage alone 4.9%–5.6%, two stages 2.5%–2.8%.
- **What remains is excess shrinkage.** The two-stage VAE loses very little information (r² only 0.03 lower than HMC), but its estimates are closer to the prior than they should be (c higher than HMC by 0.16, interval 0.11–0.22). The old VAE is the opposite: it loses information (r² lower by 0.10).

## Wrong models (16 cases with 512 outbreaks each)

| True situation | α coverage | β(t) coverage | R(t) coverage | Alarm raised | Safeguard triggered (of 512) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| Model correct | 87% | 88% | 88% | 7% | 1 | usable |
| Reporting rate is really 5% | 48% | 60% | 34% | 11% | 22 | not reliable |
| Reporting rate is really 20% | 72% | 44% | 37% | 72% | 339 | not reliable |
| Mean reporting delay 3 days | 88% | 86% | 84% | 5% | 1 | affected |
| Mean reporting delay 7 days | 87% | 77% | 73% | 4% | 1 | not reliable |
| More noise (κ=3) | 86% | 86% | 81% | 71% | 5 | affected |
| Less noise (κ=30) | 89% | 89% | 89% | 35% | 1 | usable |
| 5 initial infections | 87% | 81% | 78% | 6% | 1 | affected |
| 100 initial infections | 85% | 79% | 80% | 22% | 4 | affected |
| Population is really 50,000 | 49% | 59% | 37% | 11% | 20 | not reliable |
| Population is really 200,000 | 73% | 48% | 43% | 70% | 336 | not reliable |
| Fewer reports on weekends | 88% | 89% | 88% | 71% | 2 | usable |
| Latent period of 2 days | 84% | 65% | 58% | 4% | 1 | not reliable |
| Stochastic SIR | 89% | 86% | 84% | 6% | 1 | affected |
| β falls suddenly | 76% | 69% | 70% | 5% | 1 | not reliable |
| β rises suddenly | 79% | 75% | 71% | 10% | 13 | not reliable |

- The three categories are the same as before and were set in advance. Compared with the old VAE, "delay 3 days" and "stochastic SIR" change from usable to affected, and "delay 7 days" from affected to not reliable. The reason is that the intervals of R(t) are slightly narrower and just fall below the limits.
- **Weakness of the new VAE: too many cases.** With a reporting rate of 20%, its distance from HMC is 2.5 standard deviations (α) and 3.9 standard deviations (β(t)), against 1.2 and 1.0 for the old VAE. The RMSE of β(t) is 6.5 times the normal value, against 1.9 times for the old VAE. The same happens with a population of 200,000.
- **When this happens:** only in outbreaks whose total case count exceeds 10% × population, i.e. more than could be reported even if everybody were infected (`out_of_range.json`). These are 71% of the outbreaks, with an RMSE of β(t) of 0.95; for the others it is 0.11, about as usual. The first stage is already wrong and the second stage cannot repair it.
- **So before using real data,** check whether the total case count exceeds reporting rate × population. If the safeguard is triggered often, this also shows that the data lie outside the training range.

## Checks

- The 102 numbers in the main tables were computed again with separate code that shares no programs, and all agree.
- `tests/check_curve_map.py` checks the conversion that keeps the same infection curve: when α changes from 0.20 to 0.135 or 0.296, the median change of the daily infections is 0.45% and 0.33%, and on 99% of the days it is below 5%.
- HMC and the three versions of ABC have exactly the numbers of `../abc_mcmc_20261225/REPORT.md` (checked by a program).

## How to run it again

In the project root, run `src/evaluate_two_stage_final.py` with `select`, `test`, `reference`, `misspecification`, `timing` in this order, then `src/two_stage_out_of_range.py` and `src/plot_two_stage_final.py`. `reference` and `timing` need the raw ABC-MCMC draws (environment variable `ABC_RAW`).

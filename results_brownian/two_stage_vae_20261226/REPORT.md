# Using the new two-stage VAE on the original model

2026-12-26. The protocol is in `PROTOCOL.md`, the numbers are in `results.json` and `results_safeguard.json`. The model, the priors, and the data are unchanged, and still only the daily case counts are used.

## Conclusion

1. **α is estimated more accurately.** Only 2%–3% worse than HMC; the original VAE is 8%–10% worse.
2. **β(t) and R(t) are slightly better.** On 4,096 outbreaks the RMSE is about 1%–3% lower.
3. **Training is faster.** 7–8 minutes, against 43 minutes before.
4. **One weakness was found and fixed.** One of the three networks is completely wrong on 1 of the 4,096 outbreaks. A safeguard solves this and was verified on another 4,096 new outbreaks.

## Compared with HMC (256 outbreaks)

| | α RMSE ÷ HMC | α distance from HMC (standard deviations) | β(t) distance from HMC |
|---|---:|---:|---:|
| New VAE, three seeds | 1.021–1.027 | 0.23–0.24 | 0.15–0.16 |
| Original VAE, five seeds | 1.078–1.099 | 0.37–0.45 | 0.29–0.34 |

For β(t), the RMSE of both is within 1%–3% of HMC, with no visible difference between them.

## Compared with the truth (4,096 outbreaks)

| | α RMSE | β(t) RMSE | R(t) RMSE | α coverage | β(t) coverage | R(t) coverage |
|---|---:|---:|---:|---:|---:|---:|
| New, seed 3101 | 0.0328 | 0.1239 | 0.606 | 88.8% | 88.8% | 87.3% |
| New, seed 3102 | 0.0328 | 0.1235 | 0.606 | 88.9% | 88.7% | 87.1% |
| New, seed 3103 (main model) | 0.0327 | **0.1708** | **0.890** | 89.1% | 88.8% | 87.4% |
| Original, five seeds | 0.0339–0.0346 | 0.1255–0.1264 | 0.621–0.628 | 87.7%–88.6% | 88.7%–88.9% | 88.8%–89.0% |

- 90% intervals should cover 90%. For R(t) the new VAE is about 1.5 percentage points lower, so its intervals are slightly too narrow.
- The main model was chosen by the protocol (3103 is best on the validation set). Its β(t) and R(t) look very poor entirely because of 1 outbreak, see below.

## The outbreak that went wrong

Outbreak 3421 spreads very fast and is over before day 30. The first stage gets it right, but the correction of the second stage makes it worse, and β(t) becomes extremely large on the later days. The other two seeds have no problem of this size.

**Remedy:** at inference, the ELBO is estimated from the observed data before and after each correction. If it is lower by more than 1 after the correction, the answer from before is kept (`guarded` in `src/household_vae2.py`). The rule uses only the data, not the truth, and needs no new training.

The rule was added only after this failure had been seen, so it was checked on another 4,096 outbreaks that had never been used (seed 1600003):

| | α RMSE | β(t) RMSE | R(t) RMSE | Outbreaks that go back |
|---|---:|---:|---:|---:|
| Original VAE (913) | 0.0339 | 0.1256 | 0.628 | |
| Seed 3103, without safeguard | 0.0326 | 0.1538 | 0.800 | |
| Seed 3103, with safeguard | 0.0326 | 0.1237 | 0.619 | 2 |
| Seed 3101, with safeguard | 0.0327 | 0.1245 | 0.620 | 3 |
| Seed 3102, with safeguard | 0.0326 | 0.1239 | 0.620 | 3 |

3103 goes wrong again on the new data, and the safeguard removes this. It should be on by default from now on.

## Notes

- The original conclusion has not changed: α is hard to estimate mainly because the case counts carry limited information. The α slope of HMC is also only 0.42; the new VAE has 0.33–0.34.
- At inference the new VAE evaluates the likelihood 6 more times per outbreak (two rounds with 3 points each), with the safeguard about 200 more times, which still takes only a few milliseconds.
- Two more seeds were trained later, and the main evaluation on a completely new test set followed, see `../two_stage_final_20261226/REPORT.md`.

# VAE with a joint importance correction: results

The VAE is not trained again here. The frozen VAE proposes complete α–β(t) combinations, and the weights are likelihood of the cases × original prior ÷ proposal density. So that the tails are not missed, the proposal is an equal mixture of the original VAE and a version with the base standard deviation of alpha enlarged 1.5 times. The denominator of the weights uses the complete mixture density, so a wider proposal does not widen the posterior intervals artificially. The draws, the weights, and the choice of the method never use the true target parameters or the numerical reference.

This is joint importance inference assisted by the VAE, with additional calls of the SIR decoder. It uses the complete 120 days of cases for retrospective inference, is not daily particle filtering, and cannot be called an improvement of the single-pass VAE.

## Diagnosis on 16 fixed outbreaks

The first diagnosis uses the existing numerical references for 16 outbreaks that passed the convergence checks. The original proposal had concentrated weights; after the change to the mixture above it was checked with 4 random seeds. The standardized error of the posterior mean of α falls from about 0.400 to 0.051–0.058; but some repetitions still have a low ESS, so not all tails can be called reliable.

## Paired test on 512 new outbreaks

The method was fixed before the true values of the new test were read; test seed 1041001, 4096 joint draws per outbreak. Outbreaks with unstable weights were not removed.

|Parameter|RMSE before→after|90% interval coverage before→after|Mean width before→after|Interval score before→after|
|---|---|---|---|---|
|alpha|0.03456 → 0.03234|80.08% → 88.09%|0.08819 → 0.10015|0.15008 → 0.13165|
|beta|0.13404 → 0.12450|82.71% → 88.65%|0.26478 → 0.28615|0.42759 → 0.37759|

The coverage of α rises by 8.01 percentage points (paired bootstrap 95% interval 5.08–11.33), that of β by 5.94 percentage points (4.98–7.04). The interval score, which penalizes both excessive width and misses, improves as well. For β this is marginal coverage by day, not simultaneous coverage of the whole path. The 512 outbreaks are one small test with the same mechanism, so overall calibration at 90% cannot be claimed.

## Important limitations and use

Of the 512 outbreaks, 46 trigger the diagnostic flag ESS<100 or largest single weight >0.1. The lowest ESS is about 1.86 and the largest weight about 0.732, so some results may be very unstable; an outbreak without a flag is not proven reliable either. For complete results see fresh_metrics.json. The weighted inference took about 103.4 seconds (512 outbreaks on this computer; no guarantee for other machines).

The default VAE and its weights are unchanged. Optional experimental entry point:

```bash
python run.py predict-brownian counts.npy --importance-draws 4096 --output weighted.npz
```

It also returns importance_ess, importance_max_weight, importance_unstable; the intervals must not be trusted while these flags are ignored. The concentrated weights still have to be solved, so this cannot replace the default prediction directly. No parameter labels, posterior teacher, calibration with the truth, or known true α/β were added.

The checks of the density under the inverse transformation, the density of the widened α proposal, and the weighted quantiles passed. The files of the main model were not changed.

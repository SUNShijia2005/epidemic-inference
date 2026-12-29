# Brownian β: continued training against new data

All physical parameters, the prior of the stochastic process, and the posterior structure are fixed, and both arms start from the same first-round weights. Both are trained for another 120 epochs with 2048 curves per epoch, 8 draws per batch, and the same optimizer settings. fixed uses the original training data again; fresh uses newly simulated cases in every epoch. Only the ELBO of the cases is used, without supervision by true values and without widening the intervals afterwards.

Validation scores of the two arms (negative ELBO, smaller is better): {'fixed': 420.8318405151367, 'fresh': 419.27832794189453}; original model: 425.538. Chosen on the validation set: fresh. The original weights are a candidate in each arm, and the new test set (seed 81003, 1024 curves) was generated only after the choice. There is only one model seed, and the validation set is still the original one.

|Model|β RMSE|Daily 90% coverage|Mean interval width|
|---|---:|---:|---:|
|pilot|0.15577|70.13%|0.19599|
|fixed|0.14308|74.31%|0.20216|
|fresh|0.14382|74.17%|0.19792|

All numbers are paired comparisons on the same new test set and cannot be subtracted directly from the first-round numbers on another test set. metrics.json contains bootstrap intervals of the coverage that resample whole curves, and the coverage for each block of 30 days. The figure shows the first 6 curves, fixed in advance.

This comparison examines the effect of longer training and of more varied training data; it does not prove that one factor is the only cause of the low coverage. Both arms use 8 draws instead of the 4 of the first round, so the difference from the first round cannot be attributed to the number of epochs alone. Particle smoothers and exact posteriors have still not been compared, and numerical discretization error and model misspecification have not been tested.

## Local diagnosis of the posterior

On another 32 new curves (seed 85004), starting from the output of the chosen encoder, the original rank8 Gaussian posterior and a full-covariance Gaussian posterior were each optimized for 200 steps. Only the ELBO of the cases is optimized; the true values are used only in the evaluation before and after. This is a diagnosis by curve-by-curve optimization, not inference with one pass of the encoder, and not an exact posterior reference.

```json
{
  "same_rank8_family": {
    "initial_negative_elbo": 438.34654998779297,
    "final_negative_elbo": 438.8520164489746,
    "before": {
      "coverage90": 0.7867187261581421,
      "rmse": 0.08394742757081985
    },
    "after": {
      "coverage90": 0.8322916626930237,
      "rmse": 0.06980374455451965
    }
  },
  "full_covariance": {
    "initial_negative_elbo": 438.44512939453125,
    "final_negative_elbo": 403.4691505432129,
    "before": {
      "coverage90": 0.7867187261581421,
      "rmse": 0.08394742757081985
    },
    "after": {
      "coverage90": 0.78125,
      "rmse": 0.06978952139616013
    }
  }
}
```

## Conclusions and limitations

- Continued training on the original data and new data in every epoch give coverages of 74.31% and 74.17%, better than the 70.13% of the original model on the same test set; the two do not differ clearly. The validation set chose fresh (the choice was not made by test coverage).
- The 95% bootstrap interval for the coverage of the chosen candidate is 73.10%–75.10%, clearly below 90%. Over the first 30 days the coverage is only 57.26%.
- 32 independent diagnostic curves: local optimization with the original posterior form raises the coverage 78.67%→83.23%, but the negative ELBO 438.35→438.85 does not improve, so this does not show that the optimization converged or that the encoder error alone is to blame.
- Local optimization with the full covariance lowers the negative ELBO 438.45→403.47 considerably and the RMSE as well, but the coverage 78.67%→78.13% does not improve. This supports the view that the original posterior form limits the optimization of the variational objective, but not the conclusion that a wider covariance solves the calibration. The two posteriors were evaluated with different Monte Carlo draws, so small ELBO differences should not be overinterpreted.
- The local diagnosis has only 32 curves and cannot be compared directly with the coverage on the 1024 curves of the main test. Without an exact posterior reference, the sources of the approximation error cannot all be separated, and no fault of the Brownian model itself should be claimed.

The next step is a particle smoother or another trustworthy posterior reference on a small fixed set of cases, to check the correlation over time, the interval widths, and the numerical stability, and then a better variational posterior for time series. The present results should not be used to claim trustworthy 90% intervals.

The mathematical checks, the regression check of the original model, and the check that the reloaded chosen weights give the same predictions all passed.

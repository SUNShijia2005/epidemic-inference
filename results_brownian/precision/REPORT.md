# Brownian β: experiment on the posterior structure of the path

A Gaussian posterior is used on the standardized Brownian increments, with precision matrix I+UUᵀ where U has 24 columns. Only a 24-dimensional subspace shrinks; all other directions keep the prior variance. The covariance comes from a Cholesky factorization and keeps the full correlation over time. The mean is the old encoder (frozen) plus a new learnable residual. This is still a restricted Gaussian family, not the exact posterior.

The physical model, the size of the fluctuations, and the SIR decoder are unchanged. No temperature is used. Only the ordinary ELBO of the cases is optimized, without β labels and without adjusting interval quantiles. 100 epochs with 1024 newly simulated series each. The validation set (seed 96001) chose epoch 100; then an independent test set of 1024 curves (96003) was generated. The old model was evaluated again on the same test set.

|Method|β RMSE|Daily 90% coverage|Mean interval width|
|---|---:|---:|---:|
|previous|0.14164|73.99%|0.20158|
|precision|0.12915|77.88%|0.18699|

For the coverage by period and 95% confidence intervals from a bootstrap over whole curves, see metrics.json. The figure shows the first 6 test curves, fixed in advance. This compares the new candidate with the old model; there was no control of the old structure with the same extra training, so the gain cannot be attributed to the structure alone. Only one model seed and simulations with the same mechanism were tested; repeated seeds, a particle smoother as reference, and misspecification experiments are still needed. An average coverage near 90% would not mean that every outbreak or every period is calibrated.

## Independent confirmation of the frozen model

Another 2048 new curves (96005); the model no longer changes, and they are not used to choose a model or adjust intervals.

```json
{
  "previous": {
    "rmse": 0.14247159659862518,
    "coverage90": 0.732922375202179,
    "width90": 0.20117470622062683,
    "coverage_by_30days": [
      0.5749674439430237,
      0.7180989384651184,
      0.7965494990348816,
      0.8420735597610474
    ],
    "standardized_error_bias": 0.21436180174350739,
    "standardized_error_rms": 1.7832356691360474,
    "nominal_vs_empirical": {
      "0.5": 0.3680053651332855,
      "0.8": 0.62298583984375,
      "0.9": 0.732922375202179,
      "0.95": 0.8037475347518921
    }
  },
  "precision": {
    "rmse": 0.1299523264169693,
    "coverage90": 0.779711902141571,
    "width90": 0.1877182275056839,
    "coverage_by_30days": [
      0.8745442628860474,
      0.8010579347610474,
      0.725878894329071,
      0.7173665165901184
    ],
    "standardized_error_bias": 0.20319940149784088,
    "standardized_error_rms": 1.5537811517715454,
    "nominal_vs_empirical": {
      "0.5": 0.39832356572151184,
      "0.8": 0.6693685054779053,
      "0.9": 0.779711902141571,
      "0.95": 0.8471639156341553
    }
  }
}
```

## Calibration on independent simulations: fixes the interval coverage, not the posterior

After the model was frozen, the true simulated β of 2048 independent calibration curves (96006) is used. For each fixed day, the absolute standardized log errors are computed and the order statistic number ceil((2048+1)×0.9)=1845 is taken as q_t. The interval is exp(log center ± q_t×log standard deviation). Different days are not pooled as independent samples; the independent unit is the epidemic curve. The calibration factors were written to disk before the 4096 final test curves (96007) were generated.

|Method|Daily 90% coverage|Mean width|β RMSE|
|---|---:|---:|---:|
|previous|73.55%|0.19655|0.13992|
|raw_precision|77.84%|0.18162|0.12830|
|calibrated|89.93%|0.29636|0.12830|

This is split conformal calibration by day. If calibration curves and new curves are exchangeable, it guarantees marginal coverage over curves for each fixed day. It guarantees neither simultaneous coverage of the whole path nor conditional coverage for a given case series, and results from the same simulation mechanism do not carry over directly to real data. The calibration openly uses the true simulated β; the training of the VAE still uses no β labels. The intervals are not posterior credible intervals, and neither the posterior distribution nor the point estimates were changed. The calibrator is tied to the given model by SHA256 and cannot be reused for another model.

Reference for the method: [Angelopoulos & Bates, A Gentle Introduction to Conformal Prediction](https://arxiv.org/abs/2107.07511).

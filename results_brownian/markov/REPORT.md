# Brownian β: experiment on the posterior structure of the path

A Gaussian posterior is placed directly on the standardized log β path. Its precision matrix is the Brownian prior precision plus non-negative diagonal information returned by a neural network. The covariance comes from a Cholesky factorization and keeps the full correlation over time. The mean is the old encoder (frozen) plus a new learnable residual. This is still a restricted Gaussian family, not the exact posterior.

The physical model, the size of the fluctuations, and the SIR decoder are unchanged. No temperature is used. Only the ordinary ELBO of the cases is optimized, without β labels and without adjusting interval quantiles. 100 epochs with 1024 newly simulated series each. The validation set (seed 93001) chose epoch 100; then an independent test set of 1024 curves (93003) was generated. The old model was evaluated again on the same test set.

|Method|β RMSE|Daily 90% coverage|Mean interval width|
|---|---:|---:|---:|
|previous|0.13498|73.82%|0.19562|
|markov|0.12424|63.58%|0.13705|

For the coverage by period and 95% confidence intervals from a bootstrap over whole curves, see metrics.json. The figure shows the first 6 test curves, fixed in advance. This compares the new candidate with the old model; there was no control of the old structure with the same extra training, so the gain cannot be attributed to the structure alone. Only one model seed and simulations with the same mechanism were tested; repeated seeds, a particle smoother as reference, and misspecification experiments are still needed. An average coverage near 90% would not mean that every outbreak or every period is calibrated.

Conclusion: this structure does not solve the low coverage. The coverage goes 73.82%→63.58% and the mean interval gets narrower, so it is not adopted. Better point estimates do not show that the uncertainty is reliable.

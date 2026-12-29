# Unknown alpha and Brownian beta(t): joint VAE

The alpha of each outbreak is now unknown but constant within it. Prior log(alpha)~N(log(0.2),0.2²), the alpha prior of the earlier models. beta(t) is still a Brownian path on the log scale. rho=0.1, k=10, population 100000, 20 initial infections, and the fluctuation size 0.05 of beta are still known. There is no temperature input.

The encoder directly returns a 121-dimensional joint Gaussian approximation of the posterior (120 coordinates for the initial value/increments of beta and 1 for alpha). It starts from the base precision matrix I+UUᵀ and adds an alpha-beta shear with determinant 1, which expresses the direction in which the transmission rate and the recovery rate are confused. The result is still a joint Gaussian, and the KL is computed exactly. The time-series encoder and the new alpha output head are trained together; the old network for the initial value is frozen. The SIR decoder uses the drawn unknown alpha instead of the fixed 0.2.

Training uses only the ELBO of the cases: no labels of true parameters, no MCMC teacher, no interval calibration. For new cases, one forward pass gives posterior summaries of beta and alpha and their correlation on the log scale. Training took 60 epochs with 2048 newly simulated curves each; on 512 validation curves, epoch 60 was chosen by the ELBO alone, and only then were 2048 new test curves generated.

- beta path RMSE: 0.14510
- beta daily 90% interval coverage: 72.65%
- alpha RMSE: 0.03739
- alpha correlation: 0.4476
- alpha 90% interval coverage: 62.16%
- RMSE of the alpha prior mean, without looking at the cases: 0.04017

The results of the old fixed-alpha model on the same data with unknown alpha are in metrics.json; they only show what happens when alpha is fixed wrongly. The earlier coverage on data with known alpha cannot be compared directly with this round. This round has a single training seed and simulations from the same mechanism; beta and alpha are easier to confuse, and neither identifiability nor an accurate posterior is guaranteed.
## Use and limitations

The default `run.py predict-brownian` now uses this experimental version and returns posterior means and 90% intervals of both alpha and beta. The old weights with fixed alpha are kept and can be used by naming the checkpoint explicitly. The new version restores joint estimation, but its accuracy and the reliability of its intervals are still insufficient, so it does not count as a calibrated model. The posterior mean of alpha clearly shrinks toward the center of the prior.

Checked: the analytic gradient of the decoder with unknown alpha agrees with automatic differentiation, the joint covariance agrees with the KL computation, and the default prediction entry point works. For the first 5 case series, means and intervals agree with the batch test results; the correlation summary differs by at most about 0.000096 because of floating-point batching. The predictions use no true values and no interval calibration.

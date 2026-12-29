# Unknown alpha and Brownian beta(t): joint VAE

The alpha of each outbreak is now unknown but constant within it. Prior log(alpha)~N(log(0.2),0.2²), the alpha prior of the earlier models. beta(t) is still a Brownian path on the log scale. rho=0.1, k=10, population 100000, 20 initial infections, and the fluctuation size 0.05 of beta are still known. There is no temperature input.

The encoder directly returns a 121-dimensional joint Gaussian approximation of the posterior (120 coordinates for the initial value/increments of beta and 1 for alpha). In the precision matrix I+UUᵀ the alpha row can be correlated with the beta rows, so these are not two independent posteriors. The time-series encoder and the new alpha output head are trained together; the old network for the initial value is frozen. The SIR decoder uses the drawn unknown alpha instead of the fixed 0.2.

Training uses only the ELBO of the cases: no labels of true parameters, no MCMC teacher, no interval calibration. For new cases, one forward pass gives posterior summaries of beta and alpha and their correlation on the log scale. Training took 80 epochs with 2048 newly simulated curves each; on 512 validation curves, epoch 80 was chosen by the ELBO alone, and only then were 2048 new test curves generated.

- beta path RMSE: 0.13440
- beta daily 90% interval coverage: 66.34%
- alpha RMSE: 0.04086
- alpha correlation: 0.4273
- alpha 90% interval coverage: 43.60%
- RMSE of the alpha prior mean, without looking at the cases: 0.04217

The results of the old fixed-alpha model on the same data with unknown alpha are in metrics.json; they only show what happens when alpha is fixed wrongly. The earlier coverage on data with known alpha cannot be compared directly with this round. This round has a single training seed and simulations from the same mechanism; beta and alpha are easier to confuse, and neither identifiability nor an accurate posterior is guaranteed.

First joint attempt: alpha coverage43.60% and beta coverage66.34% remain poor. This checkpoint is retained as a diagnostic baseline, not deployed as the default. A separate coupled-posterior candidate is trained and tested on new data.

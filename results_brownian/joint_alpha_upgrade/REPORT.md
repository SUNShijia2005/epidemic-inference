# Unknown α and β(t): improving the VAE without true parameter values

α is the unknown recovery rate, constant within each outbreak. β(t) is a 120-day path whose logarithm is a Brownian motion. There is no temperature input. Fixed as before: rho=0.1, negative binomial k=10, population 100000, I0=20, daily step of log-beta 0.05. The model therefore does not estimate all epidemic parameters at once.

## What changed

flexible: adds an encoder that reads the whole case series and learns the posterior mean, the diagonal precision, and the direction of the alpha-beta correlation. The base precision is relaxed from I+UUᵀ to diag(d(y))+UUᵀ, still a joint Gaussian.

curved: also adds a centered quadratic shear from alpha to beta, which expresses curved relations between the parameters. The Jacobian determinant of the transformation is 1, so the KL is still computed exactly. The SIR decoder, the priors, the ELBO weights, and the interval quantiles did not change.

## Separation of information and model selection

The encoder reads case counts only. Training and validation use only the likelihood of the cases and the priors fixed in advance. They never read the true alpha/beta, the hidden number of infections, the noise-free mean of the cases, an MCMC teacher, or calibration results. The input scaling comes from the earlier training cases, and the earlier weights were also trained with the ELBO of the cases. Predictions use the complete 120-day series, so this is retrospective smoothing, not online filtering.

Both candidates were trained for 160 epochs with 2048 new simulated case series per epoch (seeds 200000–200159). The weights of each were chosen on the same validation set, 210001, with the validation ELBO from 64 draws. The original model and the two candidates were then compared with the validation ELBO from 256 draws. The 2048 new test outbreaks, 220001, were generated only after the hash of the weights and the selection had been locked. Only this evaluation script uses the true parameters, for scores and figures; they were not used to train, to adjust intervals, or to select a model.

## Results on the same new test set

|Model|Parameter|RMSE↓|90% interval coverage|Mean width|90% interval score↓|
|---|---|---:|---:|---:|---:|
|previous|alpha|0.03903|61.47%|0.06443|0.23445|
|previous|beta|0.12954|73.01%|0.23383|0.50065|
|flexible|alpha|0.03512|70.02%|0.06986|0.18027|
|flexible|beta|0.12321|78.01%|0.23826|0.43551|
|curved|alpha|0.03519|80.47%|0.08644|0.15692|
|curved|beta|0.12355|83.19%|0.26109|0.41404|

Validation negative ELBO (lower is better): {'previous': 319.6144800186157, 'flexible': 319.09397077560425, 'curved': 318.96275806427}. Selected: curved.

The interval score penalizes both intervals that are too wide and intervals that miss the truth. The beta coverage is marginal coverage by day, not simultaneous coverage of the whole path. The 95% bootstrap intervals of the coverage resample whole outbreaks; see metrics.json. The figure always shows the first 3 beta paths.

The mean of the curved posterior has a closed form and its quantiles come from one-dimensional numerical integration. No SIR run and no optimization for individual outbreaks is needed. Differences between quadrature of order 128 and 256 on the validation set: {'max_interval_relative_difference_128_vs_256': 2.892967391260896e-10}. The KL, the gradients, the Jacobian of the transformation, and the limit of zero curvature were all checked numerically.

One training seed only, and simulations from the same mechanism. The new network and the extra training act together, so the gain cannot be credited to the architecture alone. Coverage below 90% has to be reported as it is, and it does not represent the exact posterior or performance on real data.

## Conclusion and use

The default prediction entry point now uses `results_brownian/joint_alpha_curved/model.pt`, chosen by the validation ELBO; the old weights are kept. On the same test set, the alpha coverage goes 61.47%→80.47% and the beta coverage 73.01%→83.19%; RMSE and interval score fall for both. The alpha correlation goes 0.4412→0.5523. The intervals are indeed wider, but their width was learned from the ELBO of the cases and not tuned with the truth; the coverage is still clearly below 90%, so the model cannot be called calibrated. The model was not trained or adjusted again after these tests.

Checked: the default CLI returns seven groups of fields with finite values; the tests of the KL of the curved transformation, the gradient of the compiled likelihood, and the single encoder call passed. alpha is still the recovery rate; no parameter for a temperature effect was added.

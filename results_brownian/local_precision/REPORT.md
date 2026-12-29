# ELBO optimization for each outbreak with the same posterior form

The 20 existing case series are fixed; neither the true β nor a calibrator is read. The objective consists only of the negative binomial likelihood of the cases and the standard normal prior of the Brownian increments. The MCMC draws are used for comparison only after all optimization is finished; they are neither a teacher nor a criterion for model choice.

Compared: the original encoder; optimization of the posterior mean only; optimization of the mean and the rank-24 precision matrix together. The distribution is always N(mu,(I+UUᵀ)^(-1)) with 24 columns in U, so the posterior family is not more expressive. Each outbreak has its own parameters, with no shared training parameters. Both arms run 1500 steps with 32 antithetic draws per step; the mean is preconditioned with the initial posterior scale, and the objective is still the ordinary ELBO.

For each outbreak, the result is chosen among steps 0/500/1000/1500 by the ELBO of the observations only, scored with an independent Monte Carlo stream. The final report uses another stream of draws that took no part in the choice. The likelihood values and the custom backward gradient were both checked against the original PyTorch model. All 20 MCMC references pass the convergence checks set in advance.

|Method|Mean negative ELBO↓|Reference posterior probability inside the interval|Center deviation/reference standard deviation (RMS)↓|Log ratio of standard deviations (median)|
|---|---:|---:|---:|---:|
|initial|349.616|73.67%|1.004|0.960|
|mean_only|345.608|85.83%|0.110|0.960|
|mean_and_precision|345.061|87.44%|0.062|0.978|

The probability here is the share of MCMC reference draws inside the interval, not the coverage of the true β; the true β was not read. The figure always shows the first 6 outbreaks: black for MCMC, orange for the original encoder, blue for joint local optimization. For results by period, correlation over time, and each outbreak, see comparison.json and per_case.json.

Local optimization needs extra iterations for every new outbreak, so it does not mean that inference with one pass of the encoder has improved. This round proves neither a global optimum nor overall calibration, and it is not an independent test on new cases. If the same posterior form comes closer to the reference after local optimization, this supports a remaining gap in the amortized inference of the encoder; what is left may still come from optimization error, the restricted posterior form, and Monte Carlo error.

## Interpretation and next experiment

The same variational family can place its center much closer to the reference when optimized on the observed case: standardized RMS center error decreases from1.004 to0.110 with mean-only optimization and to0.062 with joint optimization. This supports a substantial amortized inference gap on these cases, rather than the discrepancy being entirely unavoidable under the chosen family. Mean-only refinement improves reference mass to85.83%; joint refinement reaches87.44%, still below90%, with the last30 days at84.68%.

No truth or MCMC teacher was used. The remaining discrepancy cannot be uniquely assigned to the variational family because global optimization was not established. The natural next experiment is an encoder initialized, short iterative ELBO refinement on newly fixed cases, comparing both inference cost and posterior quality. It must be described as additional per-case optimization, not improved one-pass VAE inference.

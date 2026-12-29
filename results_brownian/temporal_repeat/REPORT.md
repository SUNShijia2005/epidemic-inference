# Continued training of the current time-series VAE: three random seeds

The architecture, the Brownian prior, the fixed physical parameters, the rank-24 posterior, and the ordinary ELBO are unchanged. Training continues from the same current default weights with the three random seeds 151/157/163, 60 epochs each with 2048 newly simulated case series per epoch. The seed changes the simulated data, the permutations, and the Monte Carlo draws; this tests the randomness of continued training, not the stability of independent initializations from scratch. The learning rate is annealed from 0.0001 to 0.00001. Only the time-series encoder is updated.

Validation set of 1024 curves (149001); every arm includes the original model without continued training. Each arm first chooses its weights by the validation ELBO with 32 draws; the final ranking was checked on the same validation set with independent random streams and 128 draws (without the test set). Final validation negative ELBO: {'previous': 333.3875427246094, 'seed151': 333.2394275665283, 'seed157': 333.2320566177368, 'seed163': 333.2345724105835}; selected: seed157. The 4096 new test curves (149003) were generated only after the choice had been written to disk. The true β is used only in the test evaluation; there is no supervision by parameters, no MCMC teacher, no calibration on true values, and no optimization for individual outbreaks. Inference is still one forward pass.

|Model|RMSE, all days|90% coverage, all days|RMSE, last 60 days|Coverage, last 60 days|Interval width, last 60 days|
|---|---:|---:|---:|---:|---:|
|previous|0.11567|83.79%|0.15416|80.30%|0.27688|
|seed151|0.11443|84.20%|0.15249|80.91%|0.27821|
|seed157|0.11436|84.24%|0.15239|81.00%|0.27966|
|seed163|0.11439|84.24%|0.15242|81.00%|0.27909|

paired_changes.json gives intervals of the paired changes from a bootstrap over whole curves, so that the 120 days are not treated as independent samples. metrics.json contains the results for each block of 30 days and the errors of the log center. All models are compared on the same test set; the numbers must not be subtracted from those of the previous round on another test set. The results of these three seeds of continued training do not guarantee stability for every initialization or for real data.

## Interpretation

All three continuation seeds improve the paired test modestly: full90% coverage84.20% to84.24%, late60-day coverage80.91% to81.00%. The validation-selected seed157 raises late coverage by0.700 percentage points (paired curve-bootstrap95% interval0.589 to0.808 points) and reduces late RMSE0.15416 to0.15239. Late log-center RMSE falls0.27825 to0.27412 while mean interval width rises0.27688 to0.27966; thus both the center and scale change. The selected seed was not chosen by test performance.

This establishes a small repeatable benefit of stochastic continuation from this shared checkpoint, not convergence to the optimum or robustness across independent initializations. The remaining late-period coverage of about81% is still far below90%; more training alone has not resolved undercoverage.

The selected weights are now the default for `predict-brownian`. Existing checkpoints remain intact. Predictions still use a single forward computation and return only raw posterior summaries unless an explicit legacy calibration is requested.

Default CLI reload was checked against saved test predictions and passed; only raw posterior fields are returned.

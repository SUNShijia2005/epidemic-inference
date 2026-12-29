# Original VAE: correction with a full joint precision matrix

This round changes the posterior structure of the single-pass VAE itself and uses no importance sampling or MCMC correction after the prediction. A new network on the cases returns a 121-dimensional lower triangular matrix B with positive diagonal, L_new=L_old B. The precision matrix stays positive definite, and the covariance between α and the whole path of β can be corrected beyond the original low-rank parameterization. B starts from the identity, so the initial output equals that of the original model. The existing nonlinear posterior transformation, the generative model, the priors, the case noise, and the ordinary ELBO of the observations are unchanged.

Both training arms start from the same current model: 100 epochs, 1024 new case series per epoch, 32 likelihood draws. continued trains the original structure further; fullprecision is the new structure. Both have the same amount of data and the same number of ELBO training steps; the new structure needs extra matrix computations in each step, for wall-clock times see history.json. No true parameters, reference posteriors, calibration with labels, or optimization at prediction time.

Training seeds 1110000–1110099, validation seed 1120001. Each arm chooses its weights by the validation ELBO; the choice between the arms and the hashes were then frozen with 256 validation draws, and only afterwards were the 2048 new test outbreaks with seed 1130001 generated. The true parameters are used only in the final evaluation. A prediction is still one forward pass of the network plus deterministic integration for the quantiles.

|Version|Parameter|RMSE↓|90% interval coverage|Mean interval width|Interval score↓|
|---|---|---:|---:|---:|---:|
|original|alpha|0.03296|82.23%|0.08767|0.14310|
|original|beta|0.12735|84.10%|0.26601|0.41589|
|continued|alpha|0.03284|82.67%|0.08806|0.14177|
|continued|beta|0.12695|84.41%|0.26714|0.41325|
|fullprecision|alpha|0.03284|82.76%|0.08822|0.14167|
|fullprecision|beta|0.12693|84.50%|0.26798|0.41247|

Validation negative ELBO: {'original': 321.2669401168823, 'continued': 321.2138252258301, 'fullprecision': 321.17969036102295}; selected: **fullprecision**. Check of the numerical integration: {'marginal_max_relative_change_128_256': 2.7069091578175326e-10}. One training seed, simulations with the same mechanism; the bootstrap of the coverage resamples whole outbreaks, and for β it is marginal coverage by day. These results must not be presented as the same prediction method as the earlier ones with extra importance sampling.

## Conclusion and what is kept

This round uses single-pass predictions of the original VAE throughout, without importance weighting or numerical sampling corrections. Although the validation set chose fullprecision, its difference in the test from continued training with the same budget is tiny: coverage of α 82.76% against 82.67%, of β 84.50% against 84.41%. So the new structure cannot be said to solve the low coverage. It needs more computation and parameters and therefore does not replace the current default model. The candidate checkpoint is kept and can be used with an explicit --checkpoint. The next round should not simply go on adding degrees of freedom to the covariance. For intervals of the paired errors against continued training, see structure_vs_continuation.json.

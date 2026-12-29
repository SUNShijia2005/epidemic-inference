# β(t) and unknown α: conditional covariance that changes with α

The new posterior keeps the quadratic α–β relation of the mean and lets the remaining uncertainty of the log β path, given α, change with α. With z the standardized α, the conditional residual of each day is multiplied by exp(s_t(y) tanh(z)); s_t is returned by a network from the observed cases and limited to ±0.5. The transformation is invertible and its Jacobian is computed; the new term of the KL uses Gaussian quadrature with 32 points and was checked by independent Monte Carlo and quadrature with 128 points. The transmission model, the priors, the case noise, the ELBO weights, and the interval quantiles are unchanged.

## Fair comparison

original is the default jointly trained model of the previous round; continued trains the original structure further; conditional is the new posterior. Both training arms have the same budget: 120 epochs, 1024 newly simulated case series per epoch, 32 likelihood draws, trained end to end. Training seeds 710000–710119, validation seed 720001. The input is the cases only: no true parameters, hidden states, noise-free means, reference posterior as teacher, or interval calibration. No outbreak is optimized separately, and inference is still retrospective on the whole case series.

The checkpoint of each arm is chosen by the ELBO on the validation cases, then the final version by the validation objective with 256 draws; the 2048 new test outbreaks with seed 730001 were generated only after the hashes had been locked. The true values are used only for the evaluation and the figures.

## Same new test set

|Version|Parameter|RMSE↓|90% interval coverage|Mean interval width|Interval score↓|
|---|---|---:|---:|---:|---:|
|original|alpha|0.03483|80.62%|0.08667|0.15765|
|original|beta|0.13273|83.78%|0.26489|0.43739|
|continued|alpha|0.03456|81.40%|0.08737|0.15476|
|continued|beta|0.13195|84.28%|0.26672|0.43109|
|conditional|alpha|0.03454|81.59%|0.08749|0.15454|
|conditional|beta|0.13193|84.26%|0.26671|0.43085|

Validation negative ELBO: {'original': 319.44985485076904, 'continued': 319.35341358184814, 'conditional': 319.34958934783936}; selected: **conditional**.

Check of the numerical integration: {'marginal_max_relative_change_128_256': 3.0144664124753974e-10}. The bootstrap of the coverage resamples whole outbreaks; for β it is marginal coverage by day, not simultaneous coverage. For confidence intervals of the paired RMSE changes, see metrics.json. Results from one training seed and simulations with the same mechanism do not directly represent performance on real epidemics. The figure always shows the first 3 test outbreaks.

## How to read these results

Compared with the previous version, conditional raises the coverage of α from 80.62% to 81.59% and of β from 83.78% to 84.26%, with lower RMSE and interval score; but further training of the original structure also reaches 81.40% for α and 84.28% for β. The improvement can therefore not be credited mainly to the new conditional covariance; the extra training explains most of it. The validation objectives differ only slightly. For the paired RMSE comparison of the structure against continued training, see structure_vs_continuation.json.

In the reference diagnosis under the same model on 32 fixed outbreaks, the error of the α center falls from 0.509 to 0.485 reference standard deviations and the median ratio of interval widths goes from 0.888 to 0.892, so a clear approximation error remains. The reference is used only for evaluation, not for training or model choice, and it is not a new test of overall coverage.

Using the same generative model rules out a mismatch of the models as a cause. It does not mean that the observed cases determine the latent parameters uniquely, nor that the approximate posterior learned by the VAE is the correct one. The low coverage cannot simply be put down to noise in the data: this comparison still shows a gap between the VAE posterior and the numerical reference.

The default prediction now uses conditional/model.pt, chosen on the validation set; the old version is kept. The mathematical checks and the prediction check of the default entry point on 32 outbreaks passed. This switch does not mean that the low coverage is solved.

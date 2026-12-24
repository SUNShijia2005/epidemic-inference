# Alternative training objectives for the original VAE

## Outcome and deployment

The validation-selected wake checkpoint is now the CLI default. On the common untouched 2048-case test, alpha coverage rises 81.05%→87.26% and beta pointwise coverage 84.32%→88.40%. Paired 95% bootstrap intervals for these changes are +5.18 to +7.32 percentage points for alpha and +3.83 to +4.34 points for beta. Both still under-cover nominal 90% intervals. This is a material uncertainty-estimation improvement, not a point-estimation breakthrough: RMSE changes are small and their paired intervals include zero versus the previous default.

The model learns wider posterior intervals (alpha mean width 0.08823→0.10330; beta 0.26371→0.28984). Interval scores, which penalize both width and missed truth, improve from 0.15163→0.14177 for alpha (6.5%) and 0.40885→0.39745 for beta (2.8%); paired intervals confirm improvements. No post-hoc multiplier is applied.

IWAE-DReG is retained as an experimental alternative: alpha coverage 93.02%, beta 91.63%, with wider intervals. It was not selected by the prespecified validation criterion and was not substituted after seeing the test. Ordinary continuation does not improve on the previous default. All arm results are shown below, including unfavorable results. One training seed has been tested; independent training replication remains outstanding.

The changes are exclusively in training: either a 64-sample IWAE objective with a doubly reparameterized inference-network gradient, or a 64-sample reweighted wake encoder update. Model architecture, conditional posterior family, SIR decoder, priors and inputs remain unchanged. Prediction is the raw learned VAE posterior in one encoder pass; no importance weighting or local optimization occurs at prediction. This experiment does not reuse the earlier post-hoc importance-correction results.

All three training arms begin with the current attention VAE and train on the same 81,920 fresh simulated case series (80 epochs × 1024), with 1280 updates of 64 cases and 64 likelihood draws per case. ELBO uses analytic KL with antithetic likelihood draws; IWAE uses independent samples. A third arm uses a 64-sample reweighted wake update of the same encoder: proposals and self-normalized likelihood/prior weights are held fixed while differentiating log q. This is a finite-sample biased approximation to an inclusive posterior KL gradient, with no external teacher. The wake arm was declared and started before any test data were generated. New objective density calculations add overhead, so the likelihood budget rather than exact wall time is matched. No parameter truths, external posterior teacher or calibration enter training or checkpoint selection. Common validation IWAE selects each arm including initialization; final 512-sample validation selection precedes test generation. True parameters enter only the test metrics.

Checks: flow density against forward Jacobian and an independent inverse-density implementation; finite model gradients; analytic Gaussian Monte Carlo agreement between standard and DReG gradient expectations. Source: [Tucker et al., Doubly Reparameterized Gradient Estimators](https://research.google/pubs/doubly-reparameterized-gradient-estimators-for-monte-carlo-objectives/).

|Model|Parameter|RMSE|90% coverage|Mean interval width|Interval score (lower is better)|
|---|---|---:|---:|---:|---:|
|current|alpha|0.034424|81.05%|0.088229|0.151632|
|current|beta|0.126094|84.32%|0.263711|0.408849|
|ordinary|alpha|0.034457|80.91%|0.087907|0.152283|
|ordinary|beta|0.126140|84.17%|0.261769|0.410411|
|iwae|alpha|0.034414|93.02%|0.123916|0.142576|
|iwae|beta|0.125897|91.63%|0.315651|0.397368|
|wake|alpha|0.034390|87.26%|0.103301|0.141769|
|wake|beta|0.125946|88.40%|0.289840|0.397447|

Validation: {'current': 326.52362632751465, 'ordinary': 326.5279722213745, 'iwae': 326.5054874420166, 'wake': 326.50371170043945}; selected: wake. Test: 2048 fresh epidemics, seed 1430001. Beta coverage is pointwise, not simultaneous trajectory coverage. Paired uncertainty intervals are saved in paired_comparisons.json. A single training seed does not establish robustness across training runs.

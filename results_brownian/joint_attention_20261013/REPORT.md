# Content-dependent temporal attention experiment

## Outcome

The validation-selected attention checkpoint is the new CLI default; the previous checkpoint is retained. Against the previous default, beta RMSE decreases 0.129319→0.128804 (0.40%). Ordinary continuation reaches 0.128827, so almost all this gain is explained by continued training. The attention-specific extra reduction is only 0.0000225. Alpha RMSE changes 0.033757→0.033708, with a paired interval including zero versus the previous default. Coverage is effectively unchanged (alpha 80.18%, beta 84.01% for both previous and attention versions on this test). This is a small point-estimation update, not a solution to undercoverage. Test-set percentages must not be compared directly with earlier experiments using other simulation seeds.

Training wall times were 203 seconds for attention and 185 seconds for ordinary, run concurrently. No exact hardware-speed claim is implied. The experiment uses 61,440 fresh training series per arm. Independent tests verified exact initialization equivalence, unchanged ELBO, gradient flow through the new attention and independence between cases.

The existing encoder already uses full-series dense features, pooled temporal features, and normalization over time. This experiment does not assume that the old VAE sees only local days. It adds four-head attention over the existing 120 daily feature vectors, before beta outputs and alpha pooling, to test whether content-dependent date-to-date interaction helps. Zero-initialized output projection preserves the exact original predictions at initialization. The generative SIR model, priors, posterior family and objective are unchanged.

Both arms start from the latest continued conditional VAE and receive 60 epochs of 1024 fresh simulated case series, identical simulation and likelihood-draw seeds, and 960 ELBO updates of 64 cases/32 draws. Existing weights use the same learning rate; new attention weights receive 1e-4. Counts-only validation includes initialization. Final 512-draw validation selection is frozen before generating 1024 new test cases. Truth is used only for evaluation. No labels, teacher, calibration or prediction-time optimization. Attention costs additional compute, so update counts rather than wall time are matched.

|Model|Parameter|RMSE|90% coverage|Interval score|
|---|---|---:|---:|---:|
|current|alpha|0.033757|80.18%|0.145576|
|current|beta|0.129319|84.01%|0.418923|
|ordinary|alpha|0.033717|80.27%|0.145446|
|ordinary|beta|0.128827|84.00%|0.417263|
|attention|alpha|0.033708|80.18%|0.145392|
|attention|beta|0.128804|84.01%|0.417141|

Validation scores: {'current': 318.30231857299805, 'ordinary': 318.26099967956543, 'attention': 318.26060485839844}. Selected: attention.

Single training seed; beta coverage is pointwise, not simultaneous trajectory coverage. Paired bootstrap intervals are in paired_comparisons.json. No broad claim of superiority is justified by a small single experiment.

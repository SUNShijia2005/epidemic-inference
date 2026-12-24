# Deeper refinement with bounded auxiliary gradients

The validation-selected ordinary continuation is now the CLI default. It gives modest test improvements without changing the VAE architecture or prediction procedure. Alpha RMSE change has paired bootstrap 95% interval [-0.000274, -0.000032]; beta RMSE change has interval [-0.001019, 0.000335], which includes zero. Both remain below nominal 90% coverage. The refined candidate is not deployed. Training took 924 seconds for ordinary and 973 seconds for refined in concurrent runs; these are not isolated hardware benchmarks. CLI smoke predictions have finite, ordered intervals. Comparing batch sizes 2 and the evaluation batch, means and interval endpoints agree within absolute 1e-5 (maximum observed difference 7.54e-6); correlation differences reach 4.97e-5.

1024 fresh training cases, 512 validation cases, 1024 fresh test cases. Refined:16 batches of64 cases, each adapted for256 counts-only ELBO steps; an independent512-draw paired counts check accepts a target only if its ELBO improves. Targets are cached and the student receives512 updates. Distillation gradients are capped at25% of ELBO gradient norm, with coefficient at most0.05. Ordinary:4608 ELBO updates on the identical1024-case pool. Both use4608 ELBO forward/backward updates of64 cases and32 draws, but refined adds gating and density-gradient overhead. Timings are recorded. Same architecture, decoder and priors; no true parameter labels or external posterior samples. Cached targets come solely from counts optimization. This is a fixed small experiment, not an exhaustive search.

Prediction remains one encoder forward pass. Checkpoints include unchanged initialization and are selected by validation counts only. A512-draw final validation comparison is frozen before the new test is generated. Test parameter truths are used only for metrics. No calibration or plots.

|Version|Parameter|RMSE|90% coverage|Interval score|
|---|---|---:|---:|---:|
|current|alpha|0.03306|83.20%|0.14310|
|current|beta|0.11491|84.62%|0.37923|
|ordinary|alpha|0.03291|84.08%|0.14221|
|ordinary|beta|0.11453|85.24%|0.37597|
|refined|alpha|0.03305|83.50%|0.14301|
|refined|beta|0.11488|84.90%|0.37863|

Validation scores: {'current': 324.3618907928467, 'ordinary': 324.30065155029297, 'refined': 324.36171531677246}; selected: ordinary. Single training seed and a small experiment; no claim of overall optimality.

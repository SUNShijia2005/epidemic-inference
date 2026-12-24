# Comparison with the figure sent to the teacher

Frozen latest weights evaluated on the exact historical 2048-case test used in the teacher figure. This is a retrospective paired comparison, not a new independent confirmation. No training, calibration or model selection is performed.

|Parameter|Old RMSE|Latest RMSE|Old 90% coverage|Latest 90% coverage|
|---|---:|---:|---:|---:|
|beta0|0.04098|0.04065|86.72%|88.62%|
|alpha|0.03439|0.03364|79.88%|88.72%|
|beta60|0.11839|0.11427|83.25%|88.87%|
|beta_path|0.12721|0.12378|83.12%|88.84%|

Underlying model remains unknown constant alpha with Brownian log-beta trajectories; no temperature input. Intermediate changes unfreeze joint encoder training, extend conditional posterior covariance, add temporal attention, and continue counts-only training. The latest wake objective changes encoder training using its own samples weighted by observed-count likelihood and prior divided by proposal density. Parameter truths are used only in evaluation. Prediction remains a single encoder pass with raw posterior quantiles; no post-hoc importance correction or interval multiplier.

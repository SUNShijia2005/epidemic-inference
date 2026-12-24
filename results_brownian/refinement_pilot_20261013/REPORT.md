# Counts-only refinement pilot

120 fresh training batches of32 cases (3840 unique epidemics), 256 validation cases, 1024 new test cases. Each refined batch adapts a temporary copy for8 counts-ELBO steps. The encoder then takes one ELBO plus forward-KL distillation step using samples from that adapted copy. No generating parameters or external numerical reference enter training. The ordinary control takes9 ELBO steps on each identical batch. Both have1080 ELBO forward/backward evaluations with32 draws; refined has additional density/copying overhead, so this is matched likelihood-computation budget, not identical wall time. See complete.json for timing. Hyperparameters are a fixed small pilot, not an exhaustive search.

Prediction remains one encoder forward pass. Checkpoints include unchanged initialization and are selected by validation counts only. A512-draw final validation comparison is frozen before the new test is generated. Test parameter truths are used only for metrics. No calibration or plots.

|Version|Parameter|RMSE|90% coverage|Interval score|
|---|---|---:|---:|---:|
|current|alpha|0.03370|81.35%|0.14300|
|current|beta|0.12516|84.61%|0.40546|
|ordinary|alpha|0.03370|81.35%|0.14300|
|ordinary|beta|0.12516|84.61%|0.40546|
|refined|alpha|0.03370|81.35%|0.14300|
|refined|beta|0.12516|84.61%|0.40546|

Validation scores: {'current': 329.3345756530762, 'ordinary': 329.3345756530762, 'refined': 329.3345756530762}; selected: current. Single training seed and a small experiment; no claim of overall optimality.

Both arms selected round0: their saved state tensors exactly equal the starting model. Consequently identical selected-model test metrics are expected; this is not evidence that trained candidates perform identically. None of the checked trained rounds improved the held-out selection ELBO. Production remains unchanged. This small negative pilot does not rule out other refinement budgets or objectives.

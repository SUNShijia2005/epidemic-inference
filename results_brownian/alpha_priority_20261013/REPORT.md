# Alpha-priority training with unchanged alpha values

Alpha remains lognormal with log mean log(0.2) and log SD 0.2. All beta priors, decoder settings, observation model, encoder architecture and raw single-forward prediction remain unchanged. Training uses only observed simulated counts, no parameter labels, reference posterior teacher, calibration, or test-time correction.

The candidate adds four times the alpha marginal wake cross-entropy to joint wake training, using the same self-generated joint samples and detached likelihood/prior/proposal weights. Its ideal objective is joint posterior KL plus four times alpha marginal KL, both minimized by the exact posterior, but finite-sample self-normalized weights are biased and finite network capacity can create trade-offs. This is a targeted hypothesis, not a proven diagnosis that 120 beta coordinates necessarily overwhelm alpha.

Both arms start from the current wake checkpoint and train on 61,440 new simulations, with 960 updates, 64 cases per update and 128 likelihood draws per case. Identical learning-rate schedules and simulation seeds. Validation includes initialization, then a common 512-draw validation comparison freezes selection before generating 2048 new tests. The deployment gate was stated before test generation and requires a paired alpha RMSE improvement plus no worsening of alpha/beta interval scores. It does not permit selecting a different arm after seeing test truth.

|Model|Alpha RMSE|Alpha r|Alpha coverage90|Beta RMSE|Beta pointwise coverage90|
|---|---:|---:|---:|---:|---:|
|current|0.033442|0.566|88.48%|0.125791|88.40%|
|ordinary|0.033410|0.565|89.36%|0.125741|89.05%|
|priority|0.033101|0.573|88.87%|0.125920|89.02%|

Selection: {'current': 325.0269923210144, 'ordinary': 325.0209517478943, 'priority': 325.0229229927063}; winner ordinary; deployment gate passed: False.

Paired RMSE change confidence intervals are in paired_comparisons.json. Current prior-only alpha mean RMSE: 0.040344. Single training seed.

## Follow-up

The alpha-priority arm showed exploratory alpha point improvement despite not winning joint counts validation. A separately preregistered, frozen-weight 4096-case confirmation was performed without further training. It confirmed a small alpha gain, but failed the prespecified beta non-inferiority gate, so the default remains unchanged. See [confirmation](confirmation/REPORT.md). The original first-stage selection and failed deployment decision are preserved.

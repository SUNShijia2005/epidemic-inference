# Guide to the code

From the project root, run `python run.py ...` or `python src/script_name.py ...`.

| What | File |
|---|---|
| Inference with one pass of the encoder | `infer_elbo_only.py` |
| SIR and hybrid base models | `sir_hybrid_vae.py` |
| Two-parameter simulator and numerical reference for the pure SIR model | `experiment_alpha.py` |
| MLP encoder and basic ELBO | `train_elbo_only.py` |
| Current curved posterior | `train_curved_elbo.py` |
| Control with new data in every epoch | `train_fresh_elbo.py` |
| 8 against 32 draws | `train_sampling_elbo.py` |
| Evaluation of the latest candidate | `evaluate_sampling_elbo.py` |
| Latest scatter plots of the parameters with the identity line | `plot_parameter_recovery.py` |

`evaluate_*` evaluates each stage, `summarize_*` writes reports and figures, and `diagnose_*` helps to locate problems. `train_mixture_elbo.py` is a mixture-posterior candidate that was not made the default.
`inspect_patterns.py` and `check_posterior_vs_grid.py` belong to the earlier three-parameter hybrid; check which version a checkpoint comes from.

## Separate control with temperature-driven β(t) and the same model

- `temperature_beta_vae.py`: shared simulator, temperature formula, SIR decoder, and conditional encoder.
- `train_temperature_beta.py`: trains with the ordinary ELBO, using cases and temperature only.
- `evaluate_temperature_beta.py`: choice on the validation set and evaluation on a new test set.
- `plot_temperature_beta.py`: temperature examples, recovery of β(t), scatter plots of the parameters, and the report.
- `predict_temperature_beta.py`: infers temperature-driven β(t) with one pass of the encoder.
- `improve_temperature_beta.py`: compares continued training on fixed data with new data in every epoch, without parameter supervision.
- `evaluate_temperature_improvement.py`: fixes the choice on the validation set first, then evaluates completely new test data.
- `plot_temperature_improvement.py`: figures and report comparing the old and new models on the same new curves.
- `temperature_curved_vae.py`: curved posterior with unit Jacobian, keeps the original temperature and SIR decoder.
- `train_temperature_curved.py`: compares a Gaussian and a curved posterior on the same new training data.
- `evaluate_temperature_curved.py`: fixes the choice after validation and evaluates on a new independent test set.
- `plot_temperature_curved.py`, `predict_temperature_curved.py`: figures and report of this round, and prediction with one pass of the encoder.

Here the temperature is observed and the form of the temperature function is given; the unknown parameters are β0, α, κ. The free neural residual of the original hybrid is left out for now.

## Brownian log β: separate feasibility experiment

- `brownian_beta_vae.py`: prior of the random path, SIR decoder, Gaussian posterior with correlated increments, and the ordinary ELBO.
- `experiment_brownian_beta.py`: training, choice of the model on the validation set, independent test, and figures.
- `predict_brownian_beta.py`: retrospective estimate of the path from 120 days of cases only.

The other parameters and the size of the fluctuations are fixed, and no temperature is used; see `results_brownian/README.md`.

Brownian extensions: `brownian_markov_vae.py` (failed coverage candidate), `brownian_precision_vae.py` (rank-24 information posterior), their `train_*` scripts, `check_brownian_coverage.py` (frozen-model confirmation), and `calibrate_brownian_intervals.py` (separate simulated-truth split conformal calibration).

- `refine_brownian_posterior.py`: same-family per-case mean-only / mean-and-precision observation ELBO optimization. No true beta or MCMC sample access.
- `evaluate_brownian_local.py`: post-optimization comparison against convergence-checked MCMC; does not read truth.

- `brownian_temporal_vae.py`: deployed temporal correction encoder, same Brownian prior and rank-24 posterior.
- `train_brownian_temporal.py`: same-budget MLP/temporal training and held-out evaluation.
- `brownian_fast_elbo.py`: ordinary ELBO with verified analytic decoder gradients and portable PyTorch fallback.
- `predict_brownian_beta.py`: defaults to the validation-selected temporal model; historical checkpoints remain explicit options.

- `continue_brownian_temporal.py`: three distinct stochastic continuation runs of the same temporal model.
- `evaluate_brownian_repeat.py`: validation-only selection followed by paired fresh testing and late-period diagnostics.

Joint-alpha implementation: `brownian_joint_vae.py` adds a121-dimensional joint posterior and an unknown-alpha SIR decoder; `brownian_joint_coupled.py` adds a determinant-one centered alpha-beta shear. `brownian_joint_elbo.py` retains ordinary ELBO with a verified analytic decoder and PyTorch fallback. `train_brownian_joint.py` and `train_brownian_joint_coupled.py` preserve the first attempt and revised candidate separately. Default prediction now selects the joint coupled model and returns alpha summaries as well as beta trajectories.

### Joint alpha/beta posterior upgrade

- `brownian_joint_flexible.py`: counts-only global encoder with learned joint precision scales and alpha-beta coupling.
- `brownian_joint_curved.py`: adds a centered quadratic, unit-Jacobian posterior transformation; exact KL, analytic means and numerical marginal quantiles.
- `train_brownian_joint_flexible.py` / `train_brownian_joint_curved.py`: train and select checkpoints using counts ELBO only. Neither opens a test file or scores parameter recovery.
- `evaluate_brownian_joint_upgrade.py`: freezes validation-based model choice and checkpoint hashes before generating the final test. Only this evaluation stage uses parameter truths for scoring.

No parameter-label supervision, MCMC teacher, interval calibration or per-case optimization is used. Joint-alpha prediction rejects the legacy calibration flag. Counts cover the entire 120-day series (retrospective smoothing).

### Repeated training-seed check

`train_brownian_joint_curved.py` accepts `--seed`, `--train-start`, validation/test seeds and `--out`; its original defaults are unchanged. The three-repeat protocol is in `results_brownian/joint_alpha_repeat/protocol.json`. Repeats share the frozen coupled warm start and change the new training stage's randomness and simulated cases.

`python run.py evaluate-brownian-joint-repeat` requires all three checkpoint selections to be complete, records their hashes before creating a fresh common test, and reports every run plus the previous/current references. It never changes the default checkpoint. Diagnostic grouping is prespecified; observed-case count thresholds come only from validation data. Ground-truth alpha groups are evaluation-only.

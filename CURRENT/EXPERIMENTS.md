# Experiment index

All paths start from the project root. "Latest" in old folder names and old documents does not mean the current default.

| Status | Folder in results_brownian | Purpose / conclusion |
|---|---|---|
| **Default** | joint_iwae_20261013/wake | wake training on samples drawn by the model itself; raw posterior output |
| **Latest candidate** | alpha_priority_20261013/priority | adds a loss on the marginal of α; not deployed |
| **Latest evaluation and figures** | alpha_priority_20261013/confirmation | 4096 outbreaks, seed1540001 |
| Control with the same budget | alpha_priority_20261013/ordinary | winner of the first-stage validation |
| Earlier figures for my supervisor | joint_alpha_repeat/teacher_figures | old curved model, 2048 outbreaks |
| Comparison on the same old test set | joint_iwae_20261013/teacher_comparison | default wake model re-evaluated against the earlier figures |
| Numerical reference | joint_reference_20261012_fine | 32 outbreaks with converged HMC; for diagnosis only, not for training |
| Oracle diagnosis | fixed_parameter_diagnostic_20261013 | diagnosis with one parameter known; not ordinary inference |
| Diagnosis by local fitting | quick_diagnostic_20261013 | local optimization on 16 outbreaks |
| Finished architecture experiments | joint_end_to_end_20261012, joint_conditional_20261013, joint_fullprecision_20261013, joint_attention_20261013 | joint unfreezing, conditional scale, full precision, attention |
| Not adopted | joint_importance_20261013 | weighting after prediction; not counted as an improvement of the VAE |
| No clear benefit | refinement_pilot_20261013, refinement_balanced_20261013, training_signal_audit_20261013 | earlier diagnosis of the training signal and refinement experiments |

`results_temperature/` contains models in which temperature drives β. `results_elbo/` and `results_hybrid/` hold earlier models. Their results must not be mixed. Raw data, weights, and reports all stay in their original folders.

New: `results_brownian/beta_shapes_20261014/` tests the frozen default wake model on one sinusoidal and one step-shaped β(t), without retraining. See REPORT.md in that folder.

# Figures of the current model for sharing

Source: independent test set 340001 of joint_alpha_repeat (2048 outbreaks); current_predictions.npz belongs to the current default curved weights, not to the repetition with the best test result. Nothing was trained again, calibrated, or selected.

1. 01_parameter_recovery: scatter plots of the initial β, the recovery rate α, and β on day 60 for all 2048 outbreaks; fixed days of β do not replace an evaluation of the whole path.
2. 02_data_generation: the first two test simulations, fixed in advance, random increments→β(t)→SIR and noisy reported cases. This shows how the data are generated, not a fit.
3. 03_trajectory_recovery: the first six test paths, fixed in advance, with the raw marginal 90% posterior intervals.

Each comes as PNG and PDF. The current version has no temperature input and no κ parameter. Training and inference use only the cases; the true values of the simulation appear only in these evaluation figures.

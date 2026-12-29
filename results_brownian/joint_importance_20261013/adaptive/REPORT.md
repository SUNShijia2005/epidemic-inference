# Diagnosis: more computation for outbreaks with concentrated weights

Only the 46 flagged outbreaks of the earlier 512 are treated; the target posterior, the VAE weights, and the mixture proposal are unchanged. Whether more computation is needed is decided from the observed cases and the weights only; the true parameters are used for the scores only after all decisions and results had been saved.

Each outbreak first gets 16384 draws; if ESS<100 or the largest weight >0.1, this rises to 65536. 38 outbreaks stop at 16384, 8 reach 65536. Each flagged outbreak is also checked at low budget with an independent random seed and 8192 draws, so this check is not a convergence experiment with equal budget. It requires the same weight limits and a difference in the mean of α of at most 10% of the width of the main 90% interval.

## Results

- Weight flags in the main computation: 46 outbreaks fall to 4.
- With the independent low-budget check, 12 outbreaks in total still need attention. They must not be described as reliably converged.
- The other 466 outbreaks got no extra computation and no independent check in this round; no weight flag does not mean guaranteed reliability.
- On the same 512 outbreaks the coverage is 88.48% for α and 88.83% by day for β. This is a follow-up diagnosis on a test set that was already used, not a new independent result.
- α RMSE=0.03245, β RMSE=0.12410. Compared with the previous weighted results, the RMSE of α rises slightly and that of β falls slightly; not all metrics improve.
- Extra computation in this round: about 88.7 seconds.

The budget limit, the weight limits, and the conditions of the check were recorded before the run. No outbreak was removed; the saved outputs.npz contains all 512 outbreaks and both kinds of flags. The main VAE and the default prediction are unchanged; this remains experimental extra inference.

If this is continued, the outbreaks that still have problems need numerical sampling whose convergence can be checked, not an endless increase of importance draws, and the weight problem must not be hidden. The 90% intervals still cannot be called calibrated.

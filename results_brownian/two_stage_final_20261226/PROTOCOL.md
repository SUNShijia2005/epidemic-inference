# Main evaluation of the two-stage VAE (protocol)

Written before seeds 3104 and 3105 were trained and before any of the evaluations below were run (2026-12-26 13:20, New York time).

**Aim:** replace the earlier one-stage VAE by the two-stage VAE and compute all related tables, figures, and numbers again.

**The method is fixed and no longer changes:**
- Network, training program, and training length are those of `../two_stage_vae_20261226/PROTOCOL.md`.
- Inference always uses the safeguard `guarded` (the ELBO is estimated with 64 draws; if it is lower by more than 1, go back). The rule was set on the morning of December 26; for the reason see `../two_stage_vae_20261226/REPORT.md`.
- No parameter labels, no HMC teacher, no weighting of draws at inference.

**Seeds:** 3101–3105, five in total. 3101–3103 exist already; 3104 and 3105 are trained with the same program. All five are reported. The main model is the one with the lowest validation bound.

**Evaluation:**
1. **4,096 new outbreaks (seed 1600005).** Generated only after all five networks have been trained and their hashes written to `selection.json`, and used only once. The earlier one-stage VAE (seeds 911–915) and the older default model are evaluated as well. 4,000 draws per outbreak. The results without the safeguard and the number of outbreaks that go back are reported too.
2. **The 256 outbreaks with HMC and ABC results (seed 1610001).** The data, HMC, ABC, and the scoring program (`abc_study.py`) are unchanged; only the VAE is replaced. In addition: results of the first stage alone.
3. **Wrong models.** 16 cases with 512 outbreaks each (seed 1630001), five seeds, 2,000 draws per outbreak. The three categories, the predictive check, and the comparison with HMC are unchanged.
4. **Time.** The computer has changed (2.6 GHz to 2.1 GHz), so the two-stage VAE, the one-stage VAE, HMC, standard ABC, and factorized ABC are all timed again on the present machine, on the same 8 outbreaks, one core, with no other program running. Training time is also for one core.

**Main comparison:** paired ratios of RMSE of the main model to HMC, the three versions of ABC, and the one-stage main model 913, with 95% intervals from resampling the outbreaks 5,000 times.

Good and bad results are reported alike. After the results are seen, the method no longer changes and no seed is picked.

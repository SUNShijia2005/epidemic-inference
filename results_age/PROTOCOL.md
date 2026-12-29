# Model with households and age: protocol

Written before the main runs (2026-12-26 14:30, New York time). Already done at that time: code checks; the fast approximation on 48 outbreaks (seed 1800100); HMC on 2 trial outbreaks (seed 1800110) to tune the sampler. The main data (seed 1800200) had not been generated yet.

## Model

Adds two age groups to the household model (`results_household/`): children (0–17 years) and adults.

- Infection rate of a susceptible person in group g = βc(t)·q_g·Σ_h M_gh·I_h(t)/N_h + βh·i/(n−1)^ψ. Recovery rate α. The infection rate within households does not depend on age.
- **q**: susceptibility of children relative to adults, acts on transmission in the community only. Adults have 1. Prior log q ~ N(0, 0.4²), 95% range 0.46–2.2.
- **ε**: share of community contacts reserved for the same age group; the rest mix at random by group size and number of contacts. Prior logit ε ~ N(0.2, 0.6²), median 0.55, 95% range 0.27–0.80.
- M is divided by its largest eigenvalue, so for q = 1, βc(t)/α is the reproduction number of the community.
- α, βc(t), SAR, ψ keep their priors.
- **Population:** the household sizes have the same shares as in the household model. The mix of children and adults for a given size, the ratio of contacts of children to adults (1.2), and the prior median of ε come from the UK participants of POLYMOD (`src/age_survey.py`, results in `population/survey.json`). Rare combinations are merged into similar ones.
- q = 1, ε = 0, and equal numbers of contacts give exactly the household model (checked, difference 10⁻¹⁴).

## Data

- Total cases per day: as before (reporting rate 10%, negative binomial κ = 10).
- Age of the cases: for each reported case it is known whether it is a child or an adult (binomial given the total).
- Household tests: on days 15, 30, …, 120, 250 households each time. The blood test shows for each person whether they were ever infected (by age); the PCR test is used only for how many members are infectious now, not for who they are.

| Code | Data | What is done |
|---|---|---|
| G | case counts by age | HMC, VAE |
| GD | G + household tests | HMC, VAE |
| T, TD, etc. | case counts without age, or only one round of blood tests | fast approximation only |

## Questions and methods

1. **With age in the model, which parameters can be estimated?** 32 outbreaks (seed 1800200), HMC for both G and GD. Two sets of data: model (generated with the equations of the analysis) and exact (stochastic simulation of 100,000 individuals, with children and adults recorded separately).
   - HMC: 8 chains, 400 warmup, 1,000 kept, target acceptance rate 0.85. Same criteria as before: split R-hat < 1.01, bulk and tail ESS ≥ 400, no divergences. Runs that fail are repeated with twice the steps (target acceptance rate 0.95 if there were divergences), and all are recorded.
   - Measures: posterior standard deviation ÷ prior standard deviation; RMSE; coverage of the 90% intervals. Same wording as before: < 0.5 can be estimated, 0.5–0.8 partly, > 0.8 hardly at all.
   - Fast approximation (Fisher information, 256 outbreaks, seed 1800300): for the other combinations of data, and for the case in which the ratio of the reporting rates of children and adults is unknown (prior standard deviation of the log ratio 0.3). Its accuracy is checked against HMC first.
2. **What happens if age is ignored?** The same 32 GD data sets without the ages, analyzed by HMC with the original household model. Look at the bias and coverage of α, SAR, ψ.
3. **VAE against HMC: can it give the same result?** Network `src/age_vae.py`; structure, training, and rules as in the two-stage VAE of the household model; the second stage checks 11 fixed points and corrects twice. Only simulated case counts, ages, and household tests are used: no parameter labels, no HMC, no calibration, no weighting at inference; the safeguard is on.
   - Seeds: 4101 for G; 4201 (main), 4202, 4203 for GD. Training length 120 + 20 + 10 epochs with 1,024 outbreaks each.
   - Same criteria as before: if the RMS difference of the posterior means is < 0.2 HMC standard deviations and the ratio of the standard deviations is 0.9–1.1, the result is called nearly the same as HMC; otherwise the difference is reported as it is.
   - Another 1,024 new outbreaks (seed 1800400) show the error against the truth, the coverage, and how often the safeguard is triggered.
4. **Time:** measured separately, two CPU cores, 8 outbreaks.

The true parameters are used only in the final evaluation. ABC-MCMC is left out: it was compared on the household model already, and the focus here is on age.

## Changes during the runs

- **15:00, target acceptance rate of HMC changed from 0.85 to 0.95.** Of the first 4 finished runs of G, 3 had divergences (2–16 each), in the corner with high SAR and low ψ, where the posterior gets narrow and the step size was too large. A trial on two of them with 0.95 gave no divergences, more effective samples, and the same time. These 4 runs were discarded and everything started again with 0.95. Runs that still have divergences are repeated with 0.98 and twice the steps. No comparison with the true parameters had been looked at when this was changed.
- **19:13, the computer restarted and the training of G 4101 and GD 4201 was interrupted.** Training continued from the saved state. The data and random numbers of each epoch depend only on the seed and the epoch, so the result is the same as without the interruption: after epochs 121–125 of G 4101 were repeated, the loss and the validation values were identical to those before, digit by digit. The training program was therefore extended so that it saves every epoch and can be resumed; the objective and the steps did not change.
- **Three files that changed later.** `code_sha256_before_formal_runs.txt` is the record from before the main runs. Afterwards only `age_identifiability.py` (target acceptance rate), `train_age_vae.py` (saving every epoch), and `age_compare.py` (keeps finished results, so that seeds trained later can be added) were changed, so their hashes are different now. The code of the model, the likelihood, HMC, and the network did not change.

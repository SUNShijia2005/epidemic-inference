# Brownian β: MCMC reference from the cases alone

20 simulated case series (seed 107001) were fixed in advance, not picked by how well they are estimated. Each has 4 independent HMC chains with 1000 warmup and 2000 kept draws per chain. The number of leapfrog steps is random between 10 and 30, and the step size is adapted during warmup only. A fixed linear preconditioner comes from the existing uncalibrated VAE, with initial offsets of scale 1, 2, 4, 8; it only helps the computation and does not change the target distribution. The target is always the negative binomial likelihood of the cases times the standard normal prior of the Brownian increments. The true β was stored separately and used for evaluation only after the diagnosis had been written to disk; no calibrator was read.

C++ likelihood differences and analytic gradients were checked element by element against automatic differentiation of the original PyTorch decoder. The same two Euler substeps per day are used; the numerical error relative to continuous time is not examined in this round.

Checked: all 120 values of log β, the 120 standardized increments, and the log posterior. Limits: rank-normalized folded split Rhat <1.01, bulk ESS and tail ESS both ≥400, and 0 events with an absolute energy error >1000 during sampling. Passing is not a mathematical proof of convergence; runs that fail cannot serve as a reliable reference.

|Outbreak|Largest Rhat|Smallest bulk ESS|Smallest tail ESS|Passed|
|---|---:|---:|---:|---|
|1|1.0036|1640|2144|True|
|2|1.0039|1130|1637|True|
|3|1.0038|1282|1309|True|
|4|1.0033|1479|1767|True|
|5|1.0045|1300|1906|True|
|6|1.0052|1653|1803|True|
|7|1.0059|1362|1901|True|
|8|1.0051|1354|1793|True|
|9|1.0071|1613|2282|True|
|10|1.0037|1499|2147|True|
|11|1.0039|1609|2067|True|
|12|1.0038|1478|1603|True|
|13|1.0055|1401|1406|True|
|14|1.0042|1374|1638|True|
|15|1.0047|1463|1642|True|
|16|1.0055|1197|1484|True|
|17|1.0052|1466|1647|True|
|18|1.0047|1581|2110|True|
|19|1.0038|1515|1808|True|
|20|1.0052|1137|1272|True|

Outbreaks that passed: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]. comparison.json contains the log ratio of the VAE/MCMC standard deviations, the mean differences, and the correlations for each outbreak. Descriptive summary of the outbreaks that passed:

```json
{
  "passed_cases": [
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20
  ],
  "n_passed": 20,
  "n_total": 20,
  "median_vae_to_mcmc_log_sd": 0.9245193105082312,
  "median_standardized_mean_offset": 0.6313459823375578,
  "vae_coverage_passed_only": 0.7479166666666667,
  "mcmc_coverage_passed_only": 0.9229166666666666
}
```

20 curves serve only to locate the problem and do not establish the overall coverage; the coverage within the subset that passed is also affected by the convergence filter. The figure always shows the first 6 outbreaks and marks those that did not converge. This round neither changed the VAE nor widened intervals with the truth.

Reference for the diagnostics: [Vehtari et al., rank normalization / folding / ESS](https://avehtari.github.io/rhat_ess/rhat_ess.html).

## Attribution to center/scale without the true beta

The share of MCMC reference draws inside the VAE intervals is computed directly; then, for diagnosis only, the center alone, the standard deviation alone, or both are replaced, and the reference posterior mass is compared. The true beta was not read, and the VAE was neither trained nor changed. Replacing moments by those of the reference is not an improvement of inference with one pass of the encoder.

```json
{
  "posterior_mass_without_truth": {
    "original_vae": {
      "mean_reference_posterior_mass": 0.7366634895833334,
      "mass_by_30days": [
        0.8740970833333331,
        0.7479629166666667,
        0.6667191666666668,
        0.6578747916666666
      ]
    },
    "reference_center_only": {
      "mean_reference_posterior_mass": 0.8595950520833333,
      "mass_by_30days": [
        0.8939764583333334,
        0.8818164583333333,
        0.8426389583333335,
        0.8199483333333333
      ]
    },
    "reference_sd_only": {
      "mean_reference_posterior_mass": 0.7776612499999999,
      "mass_by_30days": [
        0.8807989583333333,
        0.771706875,
        0.7270229166666666,
        0.73111625
      ]
    },
    "reference_center_and_sd": {
      "mean_reference_posterior_mass": 0.9005095833333333,
      "mass_by_30days": [
        0.9001722916666667,
        0.9004806250000001,
        0.9007843749999999,
        0.9006010416666667
      ]
    }
  },
  "log_beta_correlation": {
    "1": {
      "vae_mean": 0.8291566371917725,
      "mcmc_mean": 0.846841402838278,
      "mean_abs_difference": 0.024976043434531987
    },
    "7": {
      "vae_mean": 0.281960666179657,
      "mcmc_mean": 0.3499283295928404,
      "mean_abs_difference": 0.09439223906783867
    },
    "30": {
      "vae_mean": 0.21100552380084991,
      "mcmc_mean": 0.26246285031986266,
      "mean_abs_difference": 0.09279848328038828
    }
  },
  "median_log_sd_ratio_by_30days": [
    0.9903160044908519,
    0.9604722627400109,
    0.9028362369672278,
    0.8940479407164461
  ],
  "rms_mean_offset_in_reference_sd_by_30days": [
    0.34071316446107536,
    1.0356767821676014,
    1.2306734932362349,
    1.1521039133833508
  ],
  "interpretation": "Diagnostic moment swaps only, not a deployable VAE improvement; truth not read by this analysis."
}
```

## Practical conclusion

All 20 cases pass the prespecified gate (maximum rank-split Rhat 1.00709, minimum bulk ESS 1130, minimum tail ESS 1272, zero large-energy-error events). In this diagnostic set, the VAE log-center is a larger contributor to interval mismatch than log-scale alone: reference posterior mass in its intervals is 73.67%, compared with 85.96% when only the center is replaced and 77.77% when only the scale is replaced. Replacing both gives 90.05%; this is diagnostic attribution, not a new VAE method.

The first 30 days have median VAE/reference log-SD ratio 0.990; the last 30 days have ratio 0.894. Mean offsets are larger after day30. Time correlations also differ, especially beyond one day. These findings do not identify amortization error versus variational-family error on their own. The next controlled check is to optimize the same variational family per case using observation ELBO only, then compare against this reference without using truth.

The sampler does not use simulated beta labels. The observed truth coverage figures (VAE74.79%, MCMC92.29%) are descriptive for 20 curves only and do not establish population calibration. No calibration-based interval widening is included.

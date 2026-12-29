# Why α is hard to estimate from case counts alone

2026-12-24. Code `src/identifiability.py`, 256 outbreaks, seed 1620001.

## Conclusion

**If β(t) can vary freely, the case counts themselves contain no information that determines α.** For any α there is a β(t) that gives exactly the same curve of new infections. α can be estimated only because the prior assumes that β(t) changes little from day to day.

## Derivation

Let x(t) > 0 be the rate of new infections, with S₀, I₀, N known. For any α > 0 define

```
S(t)   = S0 − ∫₀ᵗ x
I_α(t) = I0·e^(−αt) + ∫₀ᵗ e^(−α(t−s)) x(s) ds          (always positive)
β_α(t) = N·x(t) / ( S(t)·I_α(t) )                      (always positive)
```

Substitution gives S' = −β_α S I_α/N = −x and I_α' = x − αI_α. So (β_α, α) solves the SIR model, and its curve of new infections is exactly x. Since α was arbitrary, this completes the proof.

**Relation to the reproduction number.** The effective reproduction number is R_eff(t) = β_α S/(Nα) = x(t) / ∫ x(s)·α e^(−α(t−s)) ds (ignoring the initial term). This is the form of methods such as Cori et al. (2013), which need the generation interval from outside; here it is an exponential distribution with mean 1/α. They need this input for the same reason that α cannot be estimated here.

## Existing literature

This non-identifiability is **not a new result**; it is in the literature:

- Pollicott, Wang & Weiss (2012), *J. Biol. Dyn.* 6(2):509–523: for a given recovery rate, almost any infection curve can be fitted exactly by an SIR model with a time-varying transmission rate.
- Mummert (2012), *J. Math. Biol.* 67(3):483–507: derives β(t) from new cases and discusses the possible range of the recovery rate.
- Hossain & Alam (2026), arXiv:2611.25440: proves for the fractional SIR (including the ordinary SIR) that with unrestricted β neither the recovery rate nor the initial number of infections is identifiable.

- Inouzhe et al. (2023), arXiv:2301.06385: estimate β(t) with Bayesian P-splines and point out that the recovery rate and β(t) cannot be identified together.
- arXiv:2610.05556 (2026): according to the abstract, it also proves that β(t) and the removal rate are not identifiable from new cases alone, and it warns that a narrower posterior may come from the prior. The full text could not be read because of access restrictions; it is the closest to the conclusion here.

So it is already known that α is hard to estimate because it is not identifiable. What is added here is the **quantitative part** below: how the smoothness of the prior determines how much can be learned about α, and how this limit relates to the errors of the VAE and HMC. The literature search was not complete, so no claim of being first is made.

## Numerical check

- For 256 outbreaks, α is set to 0.10, 0.15, 0.20, 0.30, and 0.40, β_α is derived for each, and the model is run forward: the curves of new infections differ by at most 7×10⁻¹⁵ of the peak.
- With the true α, the derivation returns the true β(t), with a largest error of 3×10⁻⁶.

## How well α can be determined even with perfect data

Suppose that every infection is seen, without noise. Given α, the curve of new infections and β(t) then correspond one-to-one, and the posterior of α can be computed exactly on a grid (formula at the top of the code).

| β daily fluctuation σ | α posterior standard deviation / prior standard deviation | α correlation | 90% interval coverage |
|---:|---:|---:|---:|
| 0.005 | 0.08 | 0.996 | 89.5% |
| 0.01 | 0.16 | 0.983 | 89.5% |
| 0.02 | 0.31 | 0.942 | 89.5% |
| **0.05 (current model)** | **0.56** | **0.80** | 89.5% |
| 0.10 | 0.66 | 0.73 | 91.0% |
| 0.20 | 0.69 | 0.74 | 91.8% |

The coverage is close to 90%, so the exact posterior was computed correctly. The 89.5% in all of the first four rows is a coincidence: another check on 1,024 outbreaks with seed 991 gives coverages of 89.6%, 90.2%, and 90.4% (σ = 0.005, 0.02, 0.05), and the outbreaks covered differ as well. For very large σ the value stays near 0.69 instead of 1 because the starting point of β still has a prior (median 0.35).

**What this means for the current model** (σ = 0.05):

- With perfect data, 56% of the prior uncertainty about α remains.
- With realistic data (reporting rate 10%, κ = 10), HMC gives about 75% (`reference_ceiling_20261224`, 256 outbreaks; 74% for the 64 outbreaks in the table below).
- More reported cases and less noise can therefore lower the 75% to 56% at best; anything more accurate needs **information beyond case counts**, such as studies of the generation interval or the infectious period.

## Realistic reported data (reporting rate 10%, κ = 10)

Each σ uses the same 64 outbreaks, analyzed with HMC; the protocol was written in advance in `protocol_noisy.json`. The table shows the posterior standard deviation of α divided by the prior standard deviation, with 95% intervals in parentheses.

| β daily fluctuation σ | Without noise | With noise | α correlation with noise | Outbreaks run again |
|---:|---:|---:|---:|---:|
| 0.01 | 0.16 | 0.55 (0.52–0.58) | 0.81 | 0 |
| 0.02 | 0.30 | 0.63 (0.60–0.65) | 0.78 | 0 |
| 0.05 | 0.54 | 0.74 (0.72–0.77) | 0.65 | 4 |
| 0.1 | 0.64 | 0.83 (0.82–0.85) | 0.49 | 11 |

- In the first run, 4 outbreaks at σ = 0.05 and 11 at σ = 0.1 failed the convergence checks. As laid down in the protocol, they were run again with a smaller step size and 6,000 draws, and all passed.
- **σ = 0.2 has no usable result:** after 37 outbreaks were run again, 11 still did not converge (largest Rhat 2.1); the four chains disagree and may sit on different modes. This point is not drawn in the figure, and no conclusion is made about it. The results of the first run are kept in `results_noisy_first_run.json`.
- The more stable β is, the easier it is to estimate α, but noise reduces the benefit: at σ = 0.01, 16% remains without noise and 55% with noise.

Figure: `alpha_information.pdf`.

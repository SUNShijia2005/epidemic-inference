# Household model: which parameters can be estimated and which data are needed (protocol)

Written before the main HMC runs (2026-12-25 23:35, New York time). Already seen at that time: HMC results of 4 trial outbreaks (seed 1700110) and the fast approximation for 256 outbreaks (seed 1700100). No inference had been run on the main data (seed 1700200).

## Model

- Households have 1 to 6 members, 100,000 people in total. Infection rate of a susceptible person = βc(t)·I(t)/N + βh·i/(n−1)^ψ; infected people recover at rate α. n is the household size, i the number of members who are infectious now.
- βc(t) and α have exactly the same priors as before. Two new parameters:
  - SAR: probability that, in a household of two, an infected person infects the other. Prior median 0.20, 95% range 0.07–0.45. βh = α·SAR/(1−SAR).
  - ψ: how much the pressure of infection on each person falls with household size. Prior N(0.75, 0.4²).
- Case counts: reporting rate 0.10, negative binomial κ = 10, 120 days, as before.
- The distribution of household sizes uses the illustrative values of the old simulator from July; it is not yet an official source.

## Four kinds of data

| Code | Data |
|---|---|
| A | daily case counts only |
| B | A + one blood test in 2000 households on day 120 (how many members were ever infected) |
| C | A + PCR tests in 250 households each on days 15, 30, …, 120 (how many members are infectious now) |
| D | A + the same 8 rounds of 250 households with both PCR and blood tests |

B, C, and D all take 2000 household visits. The tests are assumed to be perfect, and PCR positive means infectious; this is a simplification.

## Two sets of simulated outbreaks

- **model**: 32 sets of parameters drawn from the prior, data generated with the same equations as in the analysis.
- **exact**: the same 32 sets of parameters, but the epidemic comes from a stochastic simulation of individuals (Gillespie). It checks whether using equations instead of a stochastic simulation distorts the results.
- Each outbreak has the same case curve under all four kinds of data.

## Inference and evaluation

- HMC: 8 chains per outbreak, 400 warmup steps, 1000 kept, target acceptance rate 0.85. Criteria: split R-hat < 1.01 for all quantities, bulk and tail ESS ≥ 400, no divergences. Runs that fail are repeated with twice the steps and a new seed (target acceptance rate 0.95 if there were divergences), and all are recorded.
- Inference uses only the data. The true parameters are used only in the final evaluation.
- Main measure: posterior standard deviation ÷ prior standard deviation (log α, logit SAR, ψ, and the daily average for log βc(t)).
- Also reported: RMSE of the posterior mean ÷ prior standard deviation, coverage of the 90% intervals, slope of the posterior mean on the true value.
- Wording set in advance: a ratio < 0.5 means "can be estimated"; 0.5–0.8 "partly"; > 0.8 "hardly at all".
- The fast approximation (Fisher information, 256 outbreaks) is used for the curves of how many households are needed; its accuracy is checked against HMC first.
- In addition: how well each parameter can be estimated when the reporting rate is unknown too (prior standard deviation 0.5 of the log reporting rate). Fast approximation only, no HMC.

## Changes during the runs

- **01:39, HMC got one more rule:** if a set of parameters makes any rate exceed 40 per day, it is rejected at once without solving the equations. The reason: in outbreak 19 of the exact set under A, one chain started in such a region, the equations became 100 times slower, and the program got stuck. Such parameters have a prior probability of about 1.6×10⁻¹⁰, so the results are not affected. The 153 runs finished before the change were not repeated.
- At the time of the change no parameter estimates had been looked at, only the convergence.

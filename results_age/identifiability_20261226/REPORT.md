# Households and age: which parameters can be estimated

2026-12-26. The protocol is in `../PROTOCOL.md` (written before the main runs), the numbers are in `results.json`, `fisher.npz`, `results_without_age.json`, and `size_effect.json`. All data are simulated.

The model adds two age groups to the household model, children (0–17 years) and adults, and has two more unknowns: **q** (how easily children are infected in the community relative to adults) and **ε** (the share of community contacts reserved for the same age group).

## Conclusion

1. **Knowing whether a case is a child or an adult is enough to estimate q.** Without the ages, 76% of the uncertainty about q remains; with them, 27%.
2. **ε can hardly be estimated.** With case counts by age alone 88% remains, and with the household tests still 80%. Its effect on the ages of the cases is too small, so it has to come from contact surveys.
3. **Ages do not replace household tests.** Without tests, 92% remains for SAR and 95% for ψ. With PCR and blood tests, 40% remains for α, 52% for SAR, 63% for ψ.
4. **Ignoring age leads to errors, mainly in ψ.** When the data differ by age but the household model without age is used, the 90% intervals cover only 66% for ψ and 76% for βc(t). α and SAR are not affected.
5. **Using equations instead of a stochastic simulation has no visible effect.** With data from a stochastic simulation of 100,000 individuals, the remaining uncertainty differs by at most 0.01.

## Remaining uncertainty (posterior standard deviation ÷ prior standard deviation; 1 means that nothing was learned)

| Data | Computed with | α | SAR | ψ | ε | q | βc(t) |
|---|---|---:|---:|---:|---:|---:|---:|
| Total case counts only | fast approximation | 0.73 | 0.95 | 0.98 | 0.98 | 0.76 | 0.64 |
| Case counts by age (G) | HMC | 0.74 | 0.92 | 0.95 | 0.88 | 0.27 | 0.59 |
| Total case counts + PCR and blood tests | fast approximation | 0.35 | 0.53 | 0.64 | 0.89 | 0.20 | 0.43 |
| Case counts by age + PCR and blood tests (GD) | HMC | 0.40 | 0.52 | 0.63 | 0.80 | 0.19 | 0.43 |

- HMC uses 32 outbreaks, the fast approximation (Fisher information) 256. On the same 32 outbreaks the two differ by at most 0.03.
- GD has slightly larger numbers than D in the report on the household model (α 0.40 against 0.31) because the 32 outbreaks are different. On the same outbreaks, the household model without age leaves the same uncertainty as GD.

## Why the ages of the cases tell us about q but not about ε

Figure (PDF): [share of children among new infections](figures/children_share.pdf)

The three lines have the same total infections on every day (difference below 10⁻¹² of the peak). When q goes from 0.5 to 2, the share of children among all infections goes from 20% to 47%. When ε goes from 0.30 to 0.80, it only goes from 31% to 34%.

## What if children and adults have different reporting rates

If the ratio of the two reporting rates is unknown as well (95% range 0.56–1.8), the remaining uncertainty about q goes from 24% to 29% (G) or from 14% to 16% (GD). The loss is small because the two effects look different over time: a different reporting rate shifts the share of children up or down from beginning to end, while the effect of q fades as susceptible children become fewer. This holds only if the ratio of the reporting rates does not change over time.

## What happens if age is ignored

The same 32 GD data sets without the ages, analyzed with the original household model:

| | α | SAR | ψ | βc(t) |
|---|---:|---:|---:|---:|
| 90% interval coverage, with age | 88% | 88% | 91% | 89% |
| 90% interval coverage, age ignored | 88% | 88% | **66%** | **76%** |
| RMSE ÷ prior standard deviation, with age | 0.45 | 0.49 | 0.66 | 0.44 |
| RMSE ÷ prior standard deviation, age ignored | 0.41 | 0.49 | **1.05** | 0.52 |

Reason: 73% of the children live in households of four or more, but only 29% of the adults. When children are infected more easily, it looks as if larger households transmit more, and ψ is underestimated; when children are infected less easily, the opposite happens. The correlation between the error of ψ and log q is −0.69, and −0.05 once age is used. The data from the stochastic simulation give the same picture (coverage of ψ 59%, correlation −0.63).

## Checks

- 128 HMC runs all passed the first time: largest R-hat 1.008, smallest ESS 3,021, no divergences.
- HMC was checked against another sampling method that needs no gradients, on one outbreak for each kind of data; means and standard deviations agree (`check_hmc.txt`).
- 90% intervals cover the truth in 86% (data from the equations) and 91% (data from the stochastic simulation) of the cases, averaged over the five constants. Each cell has only 32 outbreaks, so the error is about ±10 percentage points.
- The model, the likelihood, and the gradients are checked in `tests/check_age.py`: equal to the household model when the ages do not matter (10⁻¹⁴), equal to the complete model that tracks more states, and equal to a separately written Python program.
- In the HMC group without age, 7 runs failed the first time and passed after the longer repetition laid down in the protocol (recorded under `repeated` in `results_without_age.json`).

## Limitations

- The tests are assumed to be perfect, and PCR positive means infectious.
- There are only two age groups. Infection within households and recovery do not depend on age; q acts on transmission in the community only.
- The ratio of contacts of children to adults is fixed at 1.2. The mix of children and adults in households comes from the UK participants of POLYMOD (2005–2006); the shares of household sizes are the illustrative values of the household model.
- q and ε have priors set in this study, see `../PROTOCOL.md`.

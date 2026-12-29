# Mathematics and algorithms

This covers only what the comparison uses. The model is exactly that of the previous stage, with no simplification for ABC.

## 1. Model

The unknowns are 121 standard normal variables z:

- α: log α = log 0.2 + 0.2·z₁₂₀
- Initial β: log β₁ = log 0.35 + 0.25·z₀
- Daily change: log β(t+1) = log β(t) + 0.05·z(t), t = 1, …, 119

Given z, the SIR model is solved with RK4 (one step per day), which gives the expected daily reports μ(t) = 0.1 × new infections of that day; the observations y(t) follow a negative binomial distribution with mean μ(t) and κ = 10, independently for each day.

All three methods answer the same question: given y, what is the posterior distribution of z.

p(z | y) ∝ N(z; 0, I) · p(y | z)

## 2. How the three methods differ

| | Needs | Gives |
|---|---|---|
| HMC | the likelihood and its gradient | draws from the exact posterior, used as the reference |
| VAE | the likelihood in training; one pass of the network at inference | an approximate distribution q(z \| y) |
| ABC-MCMC | only the ability to simulate, no likelihood | draws from the ABC posterior, not the exact posterior |

ABC has the target distribution

p_h(z | y) ∝ N(z; 0, I) · P( ‖S(y*) − S(y)‖ ≤ ε | z ), where y* is data simulated with z.

It differs from the exact posterior in two ways:

1. **Loss from the summaries:** the summaries S(y) replace the full data y.
2. **Error from the tolerance:** "close" replaces "equal". It vanishes as ε → 0, and p(z | S(y)) remains.

## 3. Summaries and distance

S holds 12 ten-day case totals after a variance-stabilizing transformation:

T(s) = 2√(k − ½) · asinh √( (s + 3/8) / (k − ¾) ), k = 100 (ten days, κ = 10)

After the transformation, the standard deviation of the reporting noise is about 1 for every total. The distance is therefore simply Euclidean, and the tolerance has a clear meaning: **h is the tolerance in multiples of the reporting noise**. For the standard version ε = h√14 (a ball in 12 dimensions then has variance exactly h² in every direction).

Why ten-day totals:

- In each outbreak the data really inform only about 5 directions (10%–90%: 3–7), so 12 totals are enough.
- In the theoretical analysis, ten-day totals carry almost the same information about α as the daily data; a distance on the daily values has 120 dimensions, mostly noise, and was clearly worse in the pilot.

## 4. Standard ABC-MCMC

Marjoram et al. (2003). In each step:

1. draw z′ from the proposal distribution q(z′ | z);
2. simulate one data set y* with z′;
3. if ‖S(y*) − S(y)‖ > ε, reject;
4. otherwise accept with probability min{1, N(z′)q(z | z′) / [N(z)q(z′ | z)]}.

Why it is correct: treat (z, y*) together as the state, with target N(z)·p(y* | z)·1{distance ≤ ε} and proposal q(z′ | z)·p(y* | z′). In the acceptance ratio p(y* | z) cancels, so the likelihood need not be known. The marginal distribution of z is p_h(z | y).

### Proposal distribution

121 dimensions are too many for a plain random walk: large steps are almost always rejected, small steps hardly move. What is done here:

- **Directions that the data can inform (at most 12):** simulate repeatedly near the current estimate, find by linear regression which directions change the summaries, then learn their mean and covariance during burn-in and keep them fixed afterwards. These directions use a pCN proposal with a multivariate t distribution as reference.
- **All other directions:** ordinary pCN, z′ = √(1−δ²)·z + δ·ξ. It leaves the prior invariant, so these directions do not affect the acceptance ratio.

Let w be the coordinates along the first kind of directions and t_ν(m, C) the reference distribution. The acceptance ratio in step 4 becomes

min{ 1, [N(w′)/t_ν(w′)] / [N(w)/t_ν(w)] }

Based on the gpCN of Rudolf and Sprungk (2018) and the likelihood-informed subspace of Cui, Law, and Marzouk (2016). The whole procedure uses only the observed case counts and simulations.

## 5. Improved version: compare each total separately

The standard version requires all 12 totals to be close **at the same time**, which is almost impossible with a small tolerance. But given z, the reporting noise of different days is independent, so the probability of being close at the same time factorizes:

E[ ∏ₖ K_h(Sₖ* − Sₖ) | z ] = ∏ₖ E[ K_h(Sₖ* − Sₖ) | z ], K_h(u) = exp(−u²/2h²)

In each step, M sets of reports are simulated from the same epidemic curve, averaged separately for each total, and multiplied:

L̂(z) = ∏ₖ (1/M) Σⱼ K_h(Sₖ*⁽ʲ⁾ − Sₖ)

The totals are independent, so the expectation of L̂ equals the left-hand side exactly, without bias. Used in MCMC (keeping L̂ of the current state, without estimating it again), this is the pseudo-marginal method. The result is still the ABC posterior with a Gaussian kernel, **without any new approximation** (Andrieu and Roberts, 2009).

The price is that it relies on the independence of the reporting noise between days. It uses slightly more knowledge of the model than the standard version but still computes no likelihood.

## 6. Regression correction

Because of the tolerance, the draws include values of z whose summaries are not exactly equal. Beaumont et al. (2002) run a weighted linear regression on the accepted draws and shift z to where the summaries would be exactly equal:

θ⁎ = θ − B̂ᵀ(S(y*) − S(y))

This step is post-processing and takes almost no time. The report lists it separately and does not mix it with the uncorrected results.

## 7. Why α shrinks toward the prior

Let a = log α and let â be the posterior mean. For any **exact** posterior, whatever the data or the algorithm, E[a | data] = â, hence

Cov(a, â) = Var(â), so

- â regressed on a: slope = Var(â)/Var(a) = r² = 1 − E[posterior variance]/prior variance
- a regressed on â: slope = 1

The first line says: **with limited information in the data, a slope below 1 is a necessary result of correct inference, not a fault of the algorithm.** The slope is 0 if the data contain no information and 1 if they determine the value completely.

The second line gives a criterion: if the slope of a on â is greater than 1, the estimates are closer to the prior than the information warrants, and only this is **excess shrinkage**. The shrinkage of any method therefore splits into two parts:

shrinkage slope = r² ÷ (slope of a on â)

r² is low when there is little information; a denominator above 1 is excess shrinkage caused by the algorithm.

### A tolerance always increases shrinkage

Write the summaries approximately as S = Jz + e, e ~ N(0, I). A tolerance h has the same effect as treating the noise variance 1 as 1 + h², hence

- â = G·S, G = e_αᵀJᵀ(JJᵀ + (1+h²)I)⁻¹
- a regressed on â: slope = 1 + h²·GGᵀ / [G(JJᵀ + I)Gᵀ] > 1

With 200 simulated outbreaks (seed 1639001), the predictions made before the main runs are:

| Tolerance h | Shrinkage slope | r² | Excess shrinkage | Posterior SD ÷ that at h=0 | 90% interval coverage | RMSE ÷ that at h=0 |
|---|---|---|---|---|---|---|
| 0 | 0.40 | 0.40 | 1.00 | 1.000 | 90.0% | 1.000 |
| 0.25 | 0.40 | 0.40 | 1.01 | 1.004 | 90.1% | 1.000 |
| 0.5 | 0.39 | 0.40 | 1.04 | 1.015 | 90.5% | 1.001 |
| 0.7 | 0.37 | 0.40 | 1.08 | 1.027 | 90.8% | 1.004 |
| 1 | 0.35 | 0.39 | 1.13 | 1.046 | 91.1% | 1.013 |
| 1.5 | 0.31 | 0.37 | 1.22 | 1.077 | 91.4% | 1.034 |
| 2 | 0.27 | 0.35 | 1.27 | 1.102 | 91.4% | 1.057 |
| 3 | 0.23 | 0.30 | 1.32 | 1.137 | 91.3% | 1.096 |

## References

- Andrieu C, Roberts GO (2009). *Annals of Statistics* 37(2):697–725.
- Beaumont MA, Zhang W, Balding DJ (2002). *Genetics* 162(4):2025–2035.
- Cui T, Law KJH, Marzouk YM (2016). *Journal of Computational Physics* 304:109–137. arXiv:1411.3688.
- Marjoram P, Molitor J, Plagnol V, Tavaré S (2003). *PNAS* 100(26):15324–15328.
- Rudolf D, Sprungk B (2018). *Foundations of Computational Mathematics* 18:309–343. arXiv:1504.03461.

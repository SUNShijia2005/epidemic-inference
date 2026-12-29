# How the VAE for the household model works

Code: `src/household_vae.py` (first stage), `src/household_vae2.py` (second stage), `src/household_match.cpp` (computation that keeps the infection curve), `src/train_household_vae.py` (training). Checks: `tests/check_household_vae.py`.

## 1. What makes it hard

The unknowns are three constants (α, SAR, ψ) and a 120-day curve βc(t).

They are tied closely in the posterior: **with a little more transmission within households, there must be a little less in the community for the case curve to fit.** This relation is curved, not a straight line. If the network gives one range for each constant and another for the curve, or connects them only linearly, draws slightly away from the center already disagree badly with the case counts. To avoid this the network has to make the ranges very narrow, and as a result the estimates shrink toward the prior.

## 2. First stage: build the structure of the model into the posterior

The network first answers an easy question: **roughly what does the infection curve look like?** For any set (α, SAR, ψ), the epidemic equations are then solved backwards: which βc(t) keeps this infection curve.

This is done day by day. At the start of day t, the total infection rate is

F(t) = βc(t)·S(t)·I(t)/N + h(t), where h(t) is the infection rate within households.

F(t) stays fixed, the constants are replaced by new ones, S, I, h change accordingly, and hence

βc′(t) = [F(t) − h′(t)]·N / [S′(t)·I′(t)]

Then the next day follows. This is exactly the relation that makes the parameters indistinguishable from case counts alone, so the strongest dependence in the posterior is right from the start and need not be learned by the network.

What the network still has to provide:

- βc(t) at the standard constants (prior medians), i.e. the infection curve;
- the distribution of the three constants: a skewed three-dimensional distribution, 22 numbers;
- small corrections of βc(t) (9 curves that change with the constants);
- the uncertainty of βc(t): a covariance built from the linearized transmission equations, with 5 coefficient curves.

The posterior density has an exact formula, so the ELBO is exact.

## 3. Second stage: check, then correct

If the answer q is exactly right, log p(z, data) − log q(z) is the same number for all z.

So 7 fixed points are taken on the answer of the first stage (the center, and each of the three constants 1.3 standard deviations up and down), and the model computes this difference and its slope there. The more it varies, the worse the answer. From these numbers a small network (two layers of 128) returns corrections of the center, the width, the skewness, and the curve. The whole procedure is done twice.

This costs 14 more likelihoods and gradients per outbreak, a few milliseconds.

## 4. Training

- Data: 1,024 newly simulated outbreaks in every epoch. The network sees only the case counts and the household tests, never the parameters.
- First stage: maximize the ELBO. Second stage: the first stage is frozen, each round of correction is trained with its own ELBO, and finally everything is fine-tuned with the reweighted wake objective (as for the earlier VAE).
- Validation: 256 simulated outbreaks; only the lower bound of the likelihood of the data is computed, without looking at the parameters.

## 5. What it does not do

- No training or calibration with true parameters.
- No training with results of HMC or ABC.
- No weighting of draws at inference. The second stage changes the distribution itself, and the draws then come directly from the corrected distribution.
- The second stage does use a few more likelihood evaluations at inference. The report lists the results of the first stage alone separately, so that its effect can be seen.

## 6. Related literature

- Iterative inference networks: Marino, Yue, Mandt (2018), *Iterative amortized inference*, PMLR 80:3403–3412; Kim et al. (2018), *Semi-amortized variational autoencoders*, PMLR 80:2678–2687. The second stage belongs to this class; the difference is that log p − log q is checked at a few fixed points here.
- Neural networks for household transmission models: *Neural Posterior Estimation for Stochastic Epidemic Models Using Final Outcome Data*, arXiv:2606.02874 (2026). It trains on labeled simulations and uses only the final number of infections per household, with constant transmission rates. Here no labels are used, the transmission rate in the community can change daily, and case counts and several rounds of household tests are used together.

The literature search was not complete, so no claim of being first is made.

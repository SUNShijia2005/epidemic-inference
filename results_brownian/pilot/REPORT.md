# Brownian log β: first feasibility experiment

β uses no temperature input. Initial value of log β ~ N(log(0.35), 0.25²), daily increments after that ~ N(0, 0.05²). β is constant within each day.
Fixed: α=0.2, ρ=0.1, k=10, population 100000, 20 initial infections; 120 days with two Euler substeps per day. The size of the random fluctuations is fixed and known.

The encoder reads the complete case series and returns a Gaussian posterior of the 120 standardized initial value/increments (diagonal covariance plus a rank-8 correction); summing them gives a correlated posterior of the path. This is retrospective smoothing. The mechanistic SIR decoder learns no extra residual.
Training uses only the likelihood of the cases and the ordinary ELBO; the true paths are used only in the test. The validation ELBO chose epoch 60. Training/validation/test seeds 71001/71002/71003; another evaluation with the same seed does not count as a new independent test.

- Independent test curves: 512
- β daily RMSE: 0.15733
- RMSE of the prior mean, without looking at the cases: 0.20410
- Daily 90% interval coverage: 70.30%
- Mean interval width: 0.20025
- Coverage for each block of 30 days: [0.5482422113418579, 0.6834635138511658, 0.75, 0.8301432132720947]

The figure shows the first 6 test curves, fixed in advance, not the best cases. The intervals are marginal by day, not a simultaneous band for the whole path.
This is a small feasibility experiment with one seed and the same mechanism for simulation and fitting. A particle smoother, the accuracy of the numerical integration, and model misspecification have not been tested, so an accurate posterior or an advantage over particle methods cannot be claimed. After the end of the epidemic the cases carry less information, and β may be determined mainly by the prior.

Conclusion of the first round: the case input lowers the RMSE by about 22.9% relative to the prior mean, but the 90% intervals cover only 70.30%, clearly too little, especially in the first 30 days (54.82%). An accurate posterior cannot be claimed yet. The next step is to diagnose how expressive the posterior is and whether training converged, instead of judging success by the fit to the cases alone.

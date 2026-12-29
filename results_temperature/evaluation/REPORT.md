# Recovery experiment with temperature-driven β(t)

## Conclusion of this round

In simulations with an observed temperature and a known response formula, the model recovers part of the changes of the transmission rate, with a path error below that of the diagnostic control which replaces the true β(t) by a constant. But the nominal 90% daily intervals cover only about 77.5%, clearly too little, so the posterior cannot be called accurate. The recovery of α is also weaker than in the earlier, different task.
The two training seeds give similar results; their validation means differ very little, so the chosen seed should not be read as reliably better than the other.

## Question of the experiment

Given the case curve and the observed temperature, and with the same temperature relation in simulation and fitting, can the model recover a time-varying β(t)?
This is not an experiment on recovering any β(t) from cases alone. The form of the temperature function is given in advance; the network does not discover an unknown temperature mechanism.

## Model used

β(t) = β0 × exp[κ × (T(t) − T(0)) / 10]. The model estimates β0, α, and the temperature effect κ together; ρ=0.10, k=10 are known.
When the temperature rises, κ>0 means a higher transmission rate and κ<0 a lower one. This is only a setting of the simulation, not a temperature law of real diseases.
The neural network encoder returns a correlated three-dimensional Gaussian posterior; the temperature formula and the SIR model form a differentiable decoder. This control has no free neural residual as in the original hybrid and is not a model with daily latent variables z_t.

## Data and separation in training

- 8,000 training curves, 800 validation curves; two training seeds with 200 epochs each.
- Training uses only cases and temperature and learns with the ordinary ELBO, without parameter labels or a posterior teacher.
- The validation set chose the model with training seed 11; the 1,000 new test curves, seed 41003, were generated only after the choice had been recorded.
- The test uses one pass of the encoder; the mean of β(t) and its daily marginal 90% intervals follow from an analytic transformation, without optimization at test time.

## β(t) results on the new test

- RMSE over all test days: 0.04277; pooled correlation: 0.9558.
- 95% interval of the RMSE from a bootstrap over whole curves: [0.03887, 0.04717].
- Actual coverage of the daily 90% intervals: 77.52%.
- Median relative RMSE per curve: 5.54% (RMSE of the curve divided by the true mean β).
- Median and 90th percentile of the RMSE per curve: 0.02037, 0.05939.
- RMSE of the change of log β relative to the first day: 0.08455.
- RMSE on days with at least 5 observed cases: 0.03018.
- Direction of the temperature effect correct: 91.40%; among the 679 curves with true |κ|≥0.15, 97.35%.

The pooled correlation reflects both the level of different curves and the change over time, so it is not evidence on its own that the time variation was recovered; κ, the error of the changes, and the figure of the paths are needed as well.
The best constant approximation of the true β(t) has an overall RMSE of 0.06784. This constant is computed from the truth and used only in the evaluation; it is neither an answer given to the model nor a usable prediction.
The 95% interval of the MSE difference between the model and the best constant approximation, from a bootstrap over curves, is [-0.004062, -0.001631]; below zero means that the time-varying prediction has the smaller error. This is the uncertainty of the test sample and does not include all the variation from training again.

## Recovery of the three unknowns

| Parameter | Correlation | RMSE | Bias | 90% coverage |
|---|---:|---:|---:|---:|
| beta0 | 0.9625 | 0.02492 | -0.00070 | 79.40% |
| alpha | 0.7581 | 0.02573 | -0.00023 | 78.20% |
| kappa | 0.9377 | 0.12257 | -0.00283 | 78.10% |

## Results of the two training seeds

| Training seed | β(t) RMSE | β(t) coverage | α correlation | κ correlation |
|---|---:|---:|---:|---:|
| 11 | 0.04277 | 77.52% | 0.7581 | 0.9377 |
| 29 | 0.04242 | 77.59% | 0.7614 | 0.9363 |

## Figures and limits of the interpretation

- [How the temperature generates the cases](../generation_example.png): the first two series of the original training set, with the temperature, the true β(t), and the cases.
- [β(t) recovery of the paths](beta_time_recovery.png): the first six of the test set, not picked by how they look.
- [Scatter plots of true and estimated parameters](parameter_recovery.png): β0, α, κ.
- [Reconstruction of the cases](case_reconstruction.png): posterior predictive check in the same observation window, not a forecast.
- The shading in the figure of the paths shows marginal credible intervals by day; it does not guarantee that the whole curve lies inside at once with 90% probability, and the time points are correlated.
- The temperature is observed over the whole window and the form of the relation is known; real data, unknown temperature mechanisms, and cases alone were not tested.
- The earlier two-parameter results are not presented as results of this experiment, and the original default weights were not replaced.

For the code and the settings fixed in advance, see the [experiment record](../PROTOCOL.md); for the raw metrics, see evaluation.json.

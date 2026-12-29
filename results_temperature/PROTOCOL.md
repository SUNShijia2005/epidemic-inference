# Recovery of temperature-driven β(t) under the same model

## Aim and limits of this round

First test whether a time-varying β(t) can be recovered from cases and temperature when the temperature relation is known. An observed temperature does not mean a known β(t). This is a separate conditional SIR VAE as control: a neural network encodes the posterior, and the decoder uses an explicit temperature function and the SIR model, for now without the free neural correction of the original hybrid. It must not be described as having learned an unknown temperature mechanism or as recovering any β(t) from the cases alone. The original default model stays unchanged.

## Common formulas for simulation and decoding

β(t) = β0 × exp[κ × (T(t) − T(0)) / 10].

- β0 is the transmission rate on the first day, α the constant recovery rate, κ the unknown temperature effect. These three global quantities are estimated for each curve, not independent daily latent variables z_t.
- log(β0) ~ N(log(0.35), 0.25²), log(α) ~ N(log(0.20), 0.20²), κ ~ N(0, 0.35²), independent of each other.
- κ can be positive or negative: a higher temperature may raise or lower the transmission rate. This is only an assumption for the simulation, not a conclusion about temperature effects in real infectious diseases.
- The temperature is generated as a smooth curve with random phase, amplitude, period, and trend, independent of the unknown parameters above.
- N=100000, I0=20, 120 days, two Euler substeps per day; known reporting rate 0.10, known negative binomial dispersion parameter k=10.
- The simulator and the decoder share the same functions for β(t), the SIR model, and the observation mean, and the special case of constant β is checked with a separate formula.

## Training and model choice

- The encoder input is log(1+y), sqrt(y), and the standardized temperature difference, 360 dimensions in total.
- The three standardized latent variables have a correlated Gaussian posterior; the MLP has layers of 256, 256, 128, and training optimizes only the ordinary ELBO.
- Training 8000 curves (seed 41001), validation 800 (41002); the normalization comes from the training inputs only.
- Two training seeds, 11 and 29, with 200 epochs each and 8 antithetic likelihood draws per curve. Both use the same training and validation data.
- Weights are saved only by the validation ELBO of the observations (32 draws). The final comparison uses the validation ELBO with five fixed random streams 43000–43004 and 64 draws; the choice is recorded before the test set is generated.
- The new test has 1000 curves, seed 41003; the results of all models are reported, and the choice is not changed because of the test.
- β0, α, κ, β(t): their true values never enter the training loss or the choice of weights. At test time there is one pass of the encoder, and the mean of β(t) and its daily marginal 90% intervals follow from an analytic transformation.

## Planned evaluation

Reported: the RMSE of β(t) over all days, the distribution of the RMSE per curve, the coverage of the daily 90% intervals, and correlation, RMSE, bias, and coverage for β0, α, κ. Also checked: the recovery of the change of β(t) relative to day 0, and the results on days that carry case information.

The figure shows the first six curves of the test set, with fixed indices, not picked by how they look. The intervals in the figure are marginal credible intervals for each day, not 90% intervals that cover the whole curve at once. The error of the best constant approximation of the true β(t) is given as a diagnostic control; this constant uses the truth and is not a usable predictor.

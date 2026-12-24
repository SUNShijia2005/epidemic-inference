# Inferring epidemic dynamics from case counts

How much can a sequence of case counts tell us about recovery and transmission? This project uses a variational autoencoder (VAE) to estimate a constant recovery rate α and a time-varying transmission rate β(t) in a susceptible–infected–recovered (SIR) model. The model takes case counts alone as input.

## What the model recovers

The default model smooths over abrupt changes in transmission. In the two simulated examples below, it overestimates β(t) near the ends of the sinusoidal curve and rounds off the sharp transitions in the step function. These examples illustrate where the estimates can miss the true trajectory.

![True and estimated transmission rates for sinusoidal and step-shaped trajectories using the default model](CURRENT/figures/04_beta_sine_step.png)

## Accuracy and uncertainty

I compared the default model with a variant that prioritizes recovery-rate accuracy. Both models were evaluated on the same 4,096 independent simulations.

| Metric | Default (wake) | α-priority variant |
| --- | ---: | ---: |
| Recovery rate α · RMSE | 0.033611 | 0.033197 |
| Transmission trajectory β(t) · RMSE | 0.124605 | 0.124780 |
| Coverage of 90% intervals for α | 88.45% | 88.87% |
| Pointwise coverage of 90% intervals for β(t) | 88.61% | 89.18% |

The variant reduced recovery-rate RMSE by 1.23%, but transmission RMSE rose by 0.14%. That increase exceeded the prespecified tolerance, so the wake model remains the default. For both models, the 90% intervals covered the true values slightly less often than intended.

## Explore the results

- [Recovery-rate comparison](CURRENT/figures/03_alpha_before_after.png) compares estimates of α against the simulated values.
- [Parameter estimates](CURRENT/figures/01_all_parameters.png) and [R(t) trajectories](CURRENT/figures/02_R_trajectories.png) show the α-priority variant. Here R(t) is defined as β(t)/α.
- [Source code](src/), [tests](tests/), and the [experiment index](CURRENT/EXPERIMENTS.md) document the implementation and experiments. Some research notes are in Chinese.
- [Figure and model records](CURRENT/models_and_figures.json) identify the source files for each figure.

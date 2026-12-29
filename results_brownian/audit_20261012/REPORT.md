# 2026-10-12: check of the VAE / SIR code and the sources of error

## Conclusion

1. **The simple SIR with constant parameters is not impossible to estimate.** On 512 newly simulated outbreaks (519001), the frozen pure SIR VAE has a correlation of 0.869, an RMSE of 0.01964, and a 90% coverage of 88.87% for the recovery rate; the numerical posterior reference of the same model has an RMSE of 0.01857 and a coverage of 88.87%. The two coverages happen to be equal in this batch, which does not mean that the posteriors are identical; the sampling interval contains 90%.
2. **The remaining error of the simple SIR looks like an error of the center; the intervals cannot simply be called too narrow.** The median ratio of VAE to reference interval width is 0.999; the RMS error of the posterior mean, in units of the reference standard deviation, is 0.214. Even the numerical posterior has a recovery error, since noisy cases do not guarantee exact recovery of each generated value.
3. **The encoder of the current time-varying VAE still leaves room for optimization.** On another 16 new case series, with covariance and curvature fixed and the posterior center adjusted by the ELBO of the cases only, the ELBO improves for 16/16 series by more than twice the paired MC standard error; the mean gain is 0.286 nats. When the base scale of the Gaussian may change as well, the mean gain is 0.311 nats. This only shows room for local optimization. It does not mean that all causes of the low coverage are known, that the exact posterior was found, or that the coverage improved. No improvement was picked by the true values of these 16 series.
4. **SIR numerical integration needs to be improved.** On 16 prior paths fixed in advance, the expected case curve from Euler with 2 steps per day differs from an accurate continuous SIR solution by a relative L1 error of 13.09% on average and 26.15% at most. With 16 steps the average is 1.66%, with 64 steps 0.41%. This is a discretization error of the case curve, not a parameter error and not a gap in coverage. The old experiments used the same discrete 2-step model for simulation and fitting, so the earlier low coverage cannot be attributed directly to this error.

## Bug checks and fixes made

- A separate NumPy SIR agrees with the current PyTorch decoder element by element (largest difference of the means this time: 0).
- A separate negative binomial PMF differs from the C++ likelihood by at most 4e-11 in absolute value; finite-difference checks of the gradients for the initial beta, several beta increments, and alpha show a largest scaled error of 2.74e-07.
- The checks of the joint posterior KL, the unit Jacobian, the gradients with nonzero curvature, the moments and intervals, and the single encoder call passed. This holds only for the samples/paths covered and does not guarantee that all code is free of bugs.
- **Fixed: the C++ likelihood interface lacked checks of shape/batch size/finite values.** Before, the low-level code could not know the bounds if a wrong array was passed; now invalid input is rejected before it enters C++. The computation for valid training and inference input is unchanged, so this does not explain the low coverage.
- This round did not change the production weights, the default prediction model, the priors, or the interval quantiles. The integrator was not swapped silently either; a new integrator changes the likelihood and needs separate verification and new training.

## Reliability and limits of the numerical reference

Numerical reference for the constant SIR: standardized latent variables in ±6, 501×501 grid; the first 32 checked with 751×751. Largest boundary mass 1.12e-07, largest change of a posterior mean 2.94e-07, largest change of an interval endpoint 0.000784. The reference still has a discretization error from the grid, so the coverage holds only for this resolution.

The constant SIR has only the constants beta and alpha as unknowns, so it must not be passed off as a reference for the complete Brownian beta(t) model. The coverage of about 80%/83% in the Brownian results belongs to a different task than the simple SIR results here, so the two cannot be compared as models for the same task.

The local ELBO adjustment is for diagnosis only. It is not a method to deploy, not a new VAE result, and not a teacher for training the encoder. `joint_diagnostic_counts.npy` is the only observed input to the optimization; no true parameter values were read. The hash of the model was confirmed to be unchanged.

## Priorities for the next step

First set up a separate verification of an accurate SIR solver, then test in a single-factor comparison how the integration accuracy affects training and recovery, with the original model kept as control. After that, improve learning for the observed error of the encoder center instead of widening intervals by hand for groups defined by the truth. Whether the Brownian model also has a major error in the posterior shape needs a reference under the same model; the present evidence does not show a single cause.

All true values and numerical references serve only for the scores of this check; they never entered training or calibration. From now on this new batch counts as diagnostic data, and the final evaluation of later models must use a new independent test set.

[Figure for the simple SIR](simple_sir_audit.png) · [figure on integration accuracy](integration_audit.png)

# Diagnosis with the other parameter fixed

The first 16 outbreaks of the earlier diagnostic set are used, fixed in advance. They are simulated, with the same case noise, the same discrete SIR model, and the same priors of the unknown parameters. This compares numerical posteriors; no VAE is trained again. Only in these two diagnoses is the true value of the other parameter given; the true value of the unknown target never enters the inference. No production model was trained, calibrated, or replaced.

|Target|Both unknown: RMSE of the numerical joint posterior|True value of the other known: numerical conditional posterior RMSE|
|---|---:|---:|
|α|0.03350|0.00416|
|β(t)|0.19713|0.16466|

The error of α falls by about 87.6%, that of β by about 16.5%. The median ratio of conditional to joint interval width is 0.084 for α (by outbreak) and 0.683 for β (by day). On these outbreaks the unknown path of β therefore adds much uncertainty to α; a fixed α helps β too, but the path of β still cannot be recovered exactly. This does not prove structural non-identifiability, nor does it clear the VAE of problems. The deviation of the VAE from the joint numerical reference under the same model still needs its own explanation.

Coverage (only 16 outbreaks, no conclusion on overall calibration): joint numerical posterior α 87.5%, β 89.48%; with known β, α 93.75%; with known α, β 82.66%. A known α did not raise the coverage of β in this batch; coverage has to be judged separately from the RMSE and the narrower intervals.

## Numerical checks

With known β, the one-dimensional grid for α goes from 1601 to 3201 points over [-8,8] of the standardized log α: largest difference of a mean or endpoint 0.00016238823, boundary mass 5.94e-91.

With known α, β uses 4 HMC chains with 1000 warmup and 2000 kept draws each. All 16 outbreaks pass rank/folded Rhat<1.01, bulk/tail ESS>=400, and no divergences among the kept draws. Largest Rhat=1.00508, smallest bulk ESS=2346, smallest tail ESS=3397. The gradient of the target with a fixed parameter passes the finite-difference check.

The sampler reuses the 121-dimensional interface. Its last dimension is an independent standard normal auxiliary variable, not an estimated α; the likelihood always uses the fixed true α. The auxiliary variable plays no part in the evaluation of β.

The joint posterior reference reuses the same cases, which passed the convergence checks before. Both sides of the comparison use numerical methods, so that the approximation error of the VAE does not mix with the effect of the fixed parameter.

## What this means for the next step

Look first at the joint inference of α–β instead of blaming the α network alone for poor estimates of α; the path of β itself may also carry too little information. The main model still has to estimate both jointly, and these better results with known true values must not be presented as results of the VAE. The 16 outbreaks show a direction and do not prove the final performance.

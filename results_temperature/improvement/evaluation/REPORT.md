# Temperature and β(t): improvement experiment with correctness constraints

## Conclusion of this round

The validation set chose the version with newly simulated cases in every epoch. On the same new test curves, the RMSE of β(t) falls from 0.04541 to 0.04413 (about 2.8% lower) and the α correlation rises from 0.7745 to 0.7852. The 90% interval coverage rises from 79.48% to 80.46%, still clearly too low. This is a small improvement, not a complete solution, and not every curve is guaranteed to get better.

## What was done

The temperature formula, the SIR model, the priors, the noise, the encoder, and the ordinary ELBO stay the same. Three versions are compared: the original model, continued training on the original 8,000 case series, and training on 8,000 newly generated case series in every epoch. The last two both start from the original model and continue for 100 epochs with the same optimizer settings. The true parameters of the new cases serve only for the simulation; the training function receives only cases and temperature.

There is no supervision by true parameters, no posterior teacher, no optimization at test time, no widening of intervals by hand, and no model choice by test results.

## Choice on the validation set

Chosen by the validation ELBO of cases and temperature only: **fresh**. Lower loss (negative ELBO) is better. The 2,000 completely new test curves (seed 54003) were generated only after the choice and the hashes of the weights had been written to selection.json. This is not the test set of the original six panels.

| Version | Validation loss |
|---|---:|
| Original model | 334.91814 |
| Continued on the original data | 334.81162 |
| New data in every epoch | 334.09071 |

## Results on the same new test data

| Version | β(t) RMSE↓ | β(t) 90% interval coverage | α correlation | κ correlation | Direction of the temperature effect correct |
|---|---:|---:|---:|---:|---:|
| Original model | 0.04541 | 79.48% | 0.7745 | 0.9374 | 93.10% |
| Continued on the original data | 0.04474 | 80.09% | 0.7815 | 0.9394 | 93.30% |
| New data in every epoch | 0.04413 | 80.46% | 0.7852 | 0.9416 | 93.55% |

## How certain is the improvement

Difference of the mean squared error of β(t), chosen minus original model: -0.0001143; 95% interval from a paired bootstrap over whole curves: [-0.0001935945350851398, -4.711694855359388e-05]. Negative values mean a smaller error.
The RMSE is smaller for 54.75% of the curves, so not every curve improves.
β(t) mean interval width: original model 0.08393, chosen model 0.08377. The intervals come directly from the learned posterior and were not widened with the truth.

## Limits of the interpretation

The model still sees the temperature, and the formula of its effect is known; this is not the estimation of any β(t) from cases alone. The decoder is still the temperature formula plus the SIR model, without the free neural residual of the original hybrid.

The three-dimensional Gaussian posterior is an approximation. As long as the coverage is below 90%, it cannot be called an accurate posterior. The model may still be biased when the cases carry little information. This round has only one seed of continued training, and the bootstrap does not include the variation from training again.

The new test was evaluated only once, after the version had been chosen; the original model, the original report, and the default entry point for predictions were not overwritten. The data for continued training come from the same simulation mechanism, so the conclusions hold only for this synthetic distribution; real diseases were not tested.

## Figures

![First six new test curves: black = truth, orange = original estimate, blue = new estimate](comparison.png)

![Parameter estimates](parameters.png)

To reproduce, run in the project folder in this order: `python src/improve_temperature_beta.py --mode fixed`, `python src/improve_temperature_beta.py --mode fresh`, `python src/evaluate_temperature_improvement.py`, `python src/plot_temperature_improvement.py`. If an evaluation record exists, the evaluation script stops to protect the frozen choice. For predictions with your own checkpoint, see the options in `python run.py predict-temperature --help`.

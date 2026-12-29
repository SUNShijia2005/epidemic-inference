# Second round: a more flexible posterior

## Conclusion

Chosen on the validation set: **Curved posterior, continued training**. On the same 2,000 completely new test curves, the RMSE of β(t) is 2.46% lower than in the previous round; the actual coverage of the 90% intervals is 83.88%. A lower validation loss alone does not show that the recovery of the parameters is clearly better; see the paired evaluation.

## What changed in this round

The temperature formula, the SIR simulator and decoder, the priors, the noise, and the kind of input stay the same. Starting from the fresh weights of the previous round, a control with a Gaussian posterior and a candidate with a curved posterior are trained side by side, 100 epochs each with 8,000 new case series per epoch. Both have the same training data and optimizer settings. The candidate adds three coefficients that let the relations in the posterior of the parameters bend; with zero coefficients it equals the original Gaussian posterior exactly.

The Jacobian determinant of the new transformation is 1, so the entropy stays exact and the KL term of the ordinary ELBO follows from the fourth moments of a Gaussian. An independent numerical check of the density confirmed the formula; the model was not taught with true parameters or other posteriors.

The validation set uses only cases and temperature. The new test (seed 62003) was generated only after the choice and the hashes of the weights had been stored. Earlier test sets were not used for tuning, and there is no optimization at test time and no widening of intervals by hand. All results are for simulations with an observed temperature and a known temperature relation; the free neural residual of the original hybrid is not included.

## Results on the same new tests

The test set differs from that of the previous round, so the absolute RMSE here cannot be compared directly with the previous report. This batch has a few curves with very large errors; all are kept in the evaluation.

| Version | Validation loss↓ | β(t) RMSE↓ | β(t) 90% coverage | α correlation | κ correlation |
|---|---:|---:|---:|---:|---:|
| Model of the previous round | 334.08779 | 0.07570 | 79.99% | 0.7788 | 0.9378 |
| Gaussian posterior, continued training | 333.97261 | 0.07385 | 81.07% | 0.7876 | 0.9403 |
| Curved posterior, continued training | 333.91802 | 0.07384 | 83.88% | 0.7878 | 0.9403 |

The mean interval width rises from 0.08211 to 0.08858; the wider intervals come from the posterior learned with the ELBO and were not enlarged afterwards with the answers.
The five worst curves of this batch contribute 70.0% of the total squared error of the previous model. The median RMSE per curve goes from 0.01938 to 0.01900. These are descriptive checks after the evaluation and are not used to remove data or choose a model.

## Paired comparison of the errors

All differences are candidate minus previous round; a negative difference of the mean squared error means an improvement. The paired bootstrap resamples whole curves, since neighboring days are not independent samples.

- Gaussian posterior, continued training: difference of the mean squared error -0.0002764, 95% interval [-0.0007250403068610467, -3.7646138662239546e-05]; lower error on 58.30% of the curves.
- Curved posterior, continued training: difference of the mean squared error -0.0002790, 95% interval [-0.0007333522939006798, -3.862414714603809e-05]; lower error on 57.80% of the curves.

Difference of the mean squared error, curved posterior minus Gaussian control with the same budget: -0.0000026, paired 95% interval: [-1.7075639789254637e-05, 8.110985186249309e-06]. If the interval contains 0, the improvement cannot be attributed clearly to the curved posterior.

## Numerical limits and limits of interpretation

For the curved posterior, means and intervals are computed from 4,096 fixed Sobol normal draws; the encoder runs only once. Before the test they were compared with 16,384 draws on the first 16 validation series; for the differences see integration_check.json. The Gaussian model still uses analytic means and intervals. Posterior draws do not fit the answer with true parameters.

The intervals are marginal by day and do not guarantee simultaneous coverage of the whole curve. There is only one seed of continued training, and the bootstrap over the test does not include the variation from training. If the coverage is clearly below 90%, the posterior still cannot be called accurate. The old weights and reports are all kept.

## Comparison figure

Black line: truth; orange dashed line: model of the previous round; blue line: model chosen by validation. The first six curves of the new test set are always shown, not picked by how they look.

![Old and new estimates](comparison.png)

To reproduce: `python run.py train-temperature-curved --mode gaussian` and `--mode curved`, then `python run.py evaluate-temperature-curved`, `python run.py plot-temperature-curved`. If a frozen evaluation exists, the evaluation script stops so that nothing is overwritten. Prediction: `python run.py predict-temperature-curved observations.npz`; the input contains only y and temperature.

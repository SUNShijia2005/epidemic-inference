# Posterior directly from the encoder: independent test results

## Conclusion

The encoder runs only once and returns the joint Gaussian approximation of the posterior of β and α (in standardized log coordinates). At test time there is no SIR solution, no grid lookup, no optimization, and no weight update. Draws are taken only after the output, to compute the means and intervals of the parameters.

This is a pure SIR control with known fixed ρ=0.10, k=10. Training guided by numerical posteriors is a new method, not the original ELBO training, and it does not mean that the complete hybrid model with the neural residual has reached these metrics.

## Training and separation of the data

- Training: 12,000 curves, seed 3101. The curves alone are used to compute the mean and covariance of the SIR grid posterior; the true parameters of the simulation are not used as training labels.
- Validation: 1,000 curves, seed 3102. The model is chosen by the validation loss of the posterior distribution, not by the test results.
- Test: 500 curves, seed 3103, generated only after the model had been chosen. The true parameters are used only for the final scores; the grid is used only as a reference check after scoring.
- Each curve has 120 days, N=100,000, I0=20. The priors of β and α are the same as in the existing two-parameter diagnosis.
- The input contains both log(1+y) and sqrt(y) and keeps the 120 time positions; the statistics for the standardization come from the training set only.
- The encoder is an MLP with hidden layers 256→256→128. It returns two means and three Cholesky coefficients, which describe the width and correlation of the joint posterior.
- Training for 160 epochs with AdamW and cosine decay of the learning rate; epoch 159 was chosen by the validation loss of the distribution.

## Objective

On the training curves, the mean μg and covariance Σg of the numerical posterior are the target distribution, and the KL from its moment-matched Gaussian to the encoder Gaussian is minimized. For a Gaussian encoder, the gradient equals that of the cross-entropy from the numerical posterior to the encoder; the numerical posterior itself need not be Gaussian.

So this is not an ordinary regression on the true parameter values. The training objective also constrains the uncertainty and the correlation of the parameters. The recorded moment KL is the KL between moment-matched Gaussians, not the true KL of the complete non-Gaussian numerical posterior.

## Test results

| Parameter | Encoder correlation | Encoder RMSE | Encoder bias | Encoder 90% coverage | Grid correlation | Grid RMSE |
|---|---:|---:|---:|---:|---:|---:|
| beta | 0.983 | 0.0165 | +0.0005 | 92.6% | 0.984 | 0.0161 |
| alpha | 0.868 | 0.0195 | -0.0001 | 92.8% | 0.883 | 0.0186 |

These are results on a new test set and cannot be compared directly with the 0.906 of the previous round on other test data.

## Is the posterior completely accurate?

No. The mean posterior standard deviation of α is 0.0186, against 0.0178 in the numerical reference.
Means and widths are fairly close, but average metrics do not show that the posterior of every curve is accurate.

β and α: the largest difference between the marginal cumulative distributions, averaged over all test curves, is 0.076 and 0.079; its 90th percentile is 0.156 and 0.165. Some curves therefore still have a clear error in the shape of the posterior.

The coverage of 92.8% is slightly above the target of 90% and should not be described as perfect calibration. So far there is only one training run and one test set of 500 curves; independent repetition is still needed.

## Check of the numerical reference

Training grid 301×301, range ±5; validation grid 401×401, range ±5.
The final test compares references of 501×501 with range ±5 and 751×751 with range ±6.
Largest change of a standardized posterior mean 0.0008354; largest change of a covariance element 0.002819; largest posterior mass at the boundary of the fine grid 4.08e-07.

## Files for reproduction

- `encoder_posterior.py`: numerical posterior targets, training, and evaluation on the frozen test set.
- `tests/check_direct_encoder.py`: checks the grid computation and the loss, and that inference calls the encoder exactly once, never calls the SIR model/grid, and does not change the weights.
- `results_encoder/direct/encoder.pt`: weights and configuration chosen on the validation set.
- `results_encoder/direct/evaluation.json`: all metrics.
- `results_encoder/direct/test_predictions.npz`: test predictions and summary of the reference.
- `results_encoder/direct/training_targets.pt`: posterior targets for training/validation, without the test posteriors.

```bash
/opt/anaconda3/envs/epidemic/bin/python encoder_posterior.py train
/opt/anaconda3/envs/epidemic/bin/python encoder_posterior.py evaluate
/opt/anaconda3/envs/epidemic/bin/python summarize_encoder.py
```

If the method is changed later because of these test results, this test set becomes development data and the final evaluation needs new held-out data.
The model aligned with the original Colab and the notebook were not replaced. The files of this round were kept locally and had not been pushed to GitHub at the time.

![Single-pass encoder](single_pass_posterior.png)

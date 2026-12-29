# α posterior: where the problem lies

## Conclusion

**The current version can no longer be explained by intervals that are too narrow.** In the strict comparison under the same pure SIR model, the median interval width of the curved posterior already reaches 99.6% of the reference, but the center still has an error.
The center here is the posterior mean of log(α); comparing with the reference posterior does not mean that every estimate should equal the true generating value.

## Comparison with frozen weights

| Model | α RMSE | 90% coverage | Interval width/reference (median) | Center error (in reference standard deviations, RMS) |
|---|---:|---:|---:|---:|
| Pure SIR + ordinary Gaussian | 0.01928 | 85.7% | 0.942 | 0.244 |
| Pure SIR + curved posterior | 0.01913 | 86.8% | 0.996 | 0.219 |
| Hybrid + curved posterior | 0.01919 | 86.9% | 0.991 | 0.217 |

On these 1,000 curves the coverage of the numerical reference for the pure SIR is 88.5%. It is not the exact posterior of the complete hybrid; the hybrid row is only an additional comparison.

## Center and width separately

The following replacements for the curved posterior of the pure SIR are diagnostic and **never enter training or actual inference**:

- Original coverage: 86.8%.
- Only the center of log(α) replaced by the reference center, encoder standard deviation kept: 88.1%.
- Encoder center kept, width and asymmetric shape of the reference interval used: 87.1%.

This supports looking at the center error first. It does not prove that one training factor is the only cause, and the reference center must not be used to patch test predictions.

## Does it happen only for curves with little information

| Groups by total observed cases (250 curves each) | Coverage, curved pure SIR | Coverage, reference in the same group |
|---|---:|---:|
| Quartile 1 (from few to many) | 88.4% | 90.8% |
| Quartile 2 (from few to many) | 89.2% | 90.0% |
| Quartile 3 (from few to many) | 82.8% | 85.2% |
| Quartile 4 (from few to many) | 86.8% | 88.0% |

The error is not limited to the group with the fewest cases. When the curves are split by whether the last 30 days hold more than 10% of all cases, both groups show a gap as well.
This share is only a rough measure of activity at the end of the observation window and does not settle whether the epidemic is over. The groups are a descriptive diagnosis; exactly 90% should not be the goal in every group.

## Next single-factor comparison

Only one thing changes, whether new training curves are generated in every epoch; the structure, the ELBO, the number of training batches, the input standardization, and the inference stay the same.
A control with continued training on fixed data runs alongside, so that the training time is not confused with the new data. No parameter labels and no posterior teacher.

## Checks and limits

- Grid: 751×751, standardized latent variables in ±6; largest boundary probability mass below 10⁻⁶.
- The α posterior means from the new code differ from the grid means saved before by less than 10⁻⁶.
- The weights are frozen and a prediction is still one forward pass of the encoder. The diagnosis did not change the model.
- Seed 11103 counts as development data from now on; new changes need a new final test set.
- A two-parameter diagnosis with known ρ/k cannot directly explain all errors of the original three-parameter Colab.

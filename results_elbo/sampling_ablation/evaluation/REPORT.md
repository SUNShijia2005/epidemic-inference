# Comparison: more ELBO draws

Before the test data were generated, the validation set chose: **Continued training, 32 draws**. This report uses 2,000 new curves with seed 13103.

The α RMSE of the chosen version is 0.67% lower than that of the current default; its coverage differs by +0.60 percentage points.

**Interpretation: a small improvement over the default model, but not all of it is due to more draws.** The new version also includes the training on new data of the previous round and the continued training of this round.
32 against 8 draws compared directly: the 95% paired interval of the MSE difference contains zero; this round does not clearly show that more draws make the point estimates of α more accurate.
The difference in the validation scores is small too, so 32 draws cannot be called reliably better than 8. The default weights have not been replaced so far.

## Why this change was tried

With the model of the previous round frozen, two batches of the original training set are each drawn 64 times at random. This checks the noise of the gradient in the output layer for the mean of α, without true parameters or a numerical reference.

| Batch | Gradient noise with 8 draws, RMS | Gradient noise with 32 draws, RMS | 32 / 8 |
|---|---:|---:|---:|
| 0 | 1.849 | 0.863 | 0.467 |
| 1 | 1.742 | 0.888 | 0.510 |

The random noise of the training signal does fall; this alone does not show that the accuracy on new data must improve.

## Setup of the comparison

- The same starting weights, model, and standardization of the training set. 8,000 newly simulated observed curves per epoch, 40 epochs.
- Seeds 30000–30039 for the new observations and 40000–40039 for the order of the batches; both branches have the same data and batches.
- The only change is the number of likelihood draws in the ordinary ELBO, 8 / 32; this is not IWAE, and the KL weight does not change.
- 32 draws need more computation, so they cannot be called better for the same computing budget.
- Weights are saved by the validation ELBO with 64 draws; the final choice uses the ELBO of the observations with five random streams of 128 draws each.
- Still only β and α are estimated, with known ρ/k. Training gets no true parameters and no reference posteriors; a prediction is one forward pass of the encoder, without curve-by-curve optimization.

## Results for α on the new test set

| Version | Correlation | RMSE | Actual coverage of the 90% intervals |
|---|---:|---:|---:|
| Current default Hybrid | 0.8830 | 0.01909 | 88.15% |
| Previous-round new-data Hybrid | 0.8843 | 0.01899 | 88.55% |
| Continued training, 8 draws | 0.8844 | 0.01898 | 88.40% |
| Continued training, 32 draws | 0.8846 | 0.01896 | 88.75% |
| Pure SIR, numerical reference | 0.8896 | 0.01858 | 90.05% |

**The pure SIR reference has no neural correction and is not the exact posterior of the complete hybrid.** It has a nonzero error even under the model that generated the cases, so the encoder is not to blame for the whole error in recovering the truth.

## Paired comparison

Paired bootstrap over the same test samples, 4,000 times; the intervals below do not include the variation from training again and play no part in the model choice.

- mc32_minus_mc8: MSE difference -0.00000070, 95% interval [-0.00000228, 0.00000084]; coverage difference +0.35 percentage points, 95% interval [+0.00, +0.75].
- mc32_minus_default: MSE difference -0.00000485, 95% interval [-0.00000797, -0.00000172]; coverage difference +0.60 percentage points, 95% interval [+0.10, +1.10].

## Choice on the validation set

| Candidate | Mean negative ELBO (lower is better) |
|---|---:|
| Current default Hybrid | 349.472610 |
| Previous-round new-data Hybrid | 349.451983 |
| Continued training, 8 draws | 349.446893 |
| Continued training, 32 draws | 349.446783 |

## Checks and limitations

- Largest mass at the grid boundary 9.25e-07; largest change of an α mean between the coarse and the fine grid on the first 32 curves 3.89e-06.
- The tests of the ordinary ELBO and the posterior transformation passed; the common inference interface calls the encoder only once and does not change the weights.
- Only one training seed and synthetic data; real cases and misspecified models were not tested.
- No direct comparison with the results of the original three-parameter Colab. The default weights for inference were not changed.

Weights of the candidate chosen by validation: `results_elbo/sampling_ablation/mc32/model.pt`.

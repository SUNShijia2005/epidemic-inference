# Single-factor comparison: new training curves in every epoch

Chosen in advance on the validation set: **Hybrid (new data in every epoch)**. The table shows 2,000 new curves generated afterwards (seed 12103).

**Conclusion: new training curves improve the center slightly but not the interval coverage, so this is not a complete solution.**
The candidate weights are kept separately, and the default weights for inference were not replaced. Training used no true parameters and no reference posteriors.

## Changes and constraints

- The only factor compared: keep using the original 8,000 curves, or generate 8,000 new curves in every epoch.
- The same starting weights, structure, standardization, optimizer schedule, 60 epochs, and ordinary ELBO with 8 draws.
- The two unknown physical parameters are still β and α; ρ=0.10, k=10 are known constants.
- Training receives only the observed curves. The true parameters are used only in the final evaluation, the grid reference only for the diagnosis after training.
- The test is still one forward pass of the encoder, without curve-by-curve optimization and without adjusted interval widths.
- The hybrid keeps the decoder of neural network + SIR; the pure SIR is a diagnostic control.

## Results for α on the new test set

| Model | Correlation | RMSE | 90% coverage |
|---|---:|---:|---:|
| Hybrid (original) | 0.8784 | 0.01923 | 88.30% |
| Hybrid (continued on fixed data) | 0.8791 | 0.01918 | 88.70% |
| Hybrid (new data in every epoch) | 0.8801 | 0.01912 | 88.35% |
| Pure SIR (original) | 0.8779 | 0.01927 | 88.45% |
| Pure SIR (continued on fixed data) | 0.8787 | 0.01922 | 88.60% |
| Pure SIR (new data in every epoch) | 0.8796 | 0.01915 | 88.40% |
| Pure SIR, numerical reference | 0.8861 | 0.01866 | 89.85% |

The numerical reference is the same model only for the pure SIR; it is not the exact posterior of the complete hybrid.

## Difference between new and fixed data

Paired bootstrap over the same test curves, 4,000 times; the 95% intervals describe only the variation of the test differences and play no part in the model choice.
MSE differences below zero mean that the point estimates are better with new data in every epoch; coverage differences are in percentage points.

- matched: MSE difference -0.0000027, 95% interval [-0.0000054, -0.0000002]; coverage difference -0.20 percentage points, 95% interval [-0.65, +0.25].
- hybrid: MSE difference -0.0000026, 95% interval [-0.0000050, -0.0000001]; coverage difference -0.35 percentage points, 95% interval [-0.75, +0.05].

## Additional check of the posterior center

RMS difference between the α posterior mean of the encoder and that of the numerical reference, in units of the reference standard deviation of α. Smaller = closer to the reference center.

- Hybrid (original): 0.221.
- Hybrid (continued on fixed data): 0.213.
- Hybrid (new data in every epoch): 0.203.
- Pure SIR (original): 0.225.
- Pure SIR (continued on fixed data): 0.217.
- Pure SIR (new data in every epoch): 0.209.

## Basis of the choice on the validation set

| Candidate | Mean negative ELBO over five random streams (lower is better) |
|---|---:|
| Hybrid (original) | 349.465065 |
| Hybrid (continued on fixed data) | 349.460794 |
| Hybrid (new data in every epoch) | 349.444789 |

## Limits of the interpretation

- This comparison has one training seed; the paired intervals do not include the variation from training again.
- New curves also increase the number of independent training samples, so it cannot be claimed that a different sampling order alone helps.
- All data are still synthetic cases from an SIR model with constant parameters; real data and interventions were not tested.
- Even the numerical reference cannot recover the generating parameters exactly from every noisy curve; an accurate posterior has an estimation error too.
- These two-parameter results must not be passed off as results of the original three-parameter Colab.

Detailed records: `selection.json`, `evaluation.json`; for the diagnosis behind this, see `../../diagnosis/REPORT.md`.

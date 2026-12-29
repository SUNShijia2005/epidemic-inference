# Back to the original training principle: ELBO experiment with observed data only

## Principles kept in this round

Training uses only the case curves, the likelihood of the SIR/neural decoder, and the priors of the latent variables. There is no supervision by true parameters, no guidance by grid posteriors, and no curve-by-curve optimization after training. The final prediction comes from one encoder call; means and intervals then follow directly from the lognormal formulas, without draws.

Only β and α are inferred, with known ρ=0.10, k=10. The neural network of the hybrid first corrects β(t), which then enters the SIR model; the residual with 4 dimensions and the correction strength 0.5 are kept. The pure SIR is the strict comparison under the same model.

## What was changed and why

- The full-sequence encoder keeps the positions of all 120 days; its input contains log1p(y) and sqrt(y), standardized at each time point with statistics of the training set.
- The encoder returns a full-covariance Gaussian; the initial standard deviation of the physical posterior is exp(-1.5), so training does not start from a very wide, random predictive distribution.
- The ordinary ELBO averages the log-likelihood over 4 antithetic random draws, which reduces the gradient noise; the KL weight is 1, and it was not changed to IWAE.
- Learning rate 0.001, cosine decay, batch 128, 160 epochs. Every 5 epochs and after the last one, the validation ELBO is computed with 16 draws from fixed random numbers, and the model is saved by the validation loss.
- The original convolutional encoder serves as a control run at the same time, with the same data, number of epochs, optimizer, and ELBO with 4 draws.

The encoder, the input processing, and the initialization are compared as one set of changes. This experiment cannot show that a single component is the only cause.

## Separation of the data

Training 8,000 curves (seed 7101); validation 500 (seed 7102); final test 1,000 (seed 9103). The labels of the generating parameters are discarded in training. The test set is evaluated only after training and the choice of the weights are finished; the posterior grid is a scoring reference computed only after the encoder output.

## Final results for α on the same test curves

| Method | Correlation | RMSE | Bias | 90% interval coverage |
|---|---:|---:|---:|---:|
| Original convolutional encoder + Hybrid | 0.872 | 0.0200 | -0.0002 | 83.2% |
| Full-sequence encoder + Hybrid | 0.885 | 0.0191 | -0.0007 | 86.4% |
| Full-sequence encoder + pure SIR | 0.885 | 0.0191 | -0.0008 | 86.8% |
| Full-sequence encoder + Hybrid (training seed 17) | 0.884 | 0.0192 | -0.0009 | 87.1% |
| Pure SIR, numerical reference | 0.893 | 0.0185 | -0.0005 | 90.0% |

The numerical reference has no neural residual and is not the exact posterior of the hybrid. It is used here only to measure the inference error of the pure SIR control and to show how much recovery the data allow when ρ and k are known.

## β and R₀ checked as well

| Method | Parameter | Correlation | RMSE | Bias | 90% interval coverage |
|---|---|---:|---:|---:|---:|
| Original convolutional encoder + Hybrid | beta | 0.981 | 0.0178 | -0.0003 | 84.1% |
| Original convolutional encoder + Hybrid | R0 | 0.976 | 0.1337 | -0.0047 | 83.8% |
| Full-sequence encoder + Hybrid | beta | 0.983 | 0.0168 | -0.0006 | 87.1% |
| Full-sequence encoder + Hybrid | R0 | 0.981 | 0.1200 | -0.0016 | 86.8% |
| Full-sequence encoder + pure SIR | beta | 0.983 | 0.0169 | -0.0008 | 86.9% |
| Full-sequence encoder + pure SIR | R0 | 0.981 | 0.1195 | +0.0002 | 87.3% |
| Full-sequence encoder + Hybrid (training seed 17) | beta | 0.983 | 0.0169 | -0.0008 | 86.8% |
| Full-sequence encoder + Hybrid (training seed 17) | R0 | 0.981 | 0.1208 | -0.0014 | 86.9% |

## Joint posterior and calibration of the α intervals

- Original convolutional encoder + Hybrid: coverage of the joint 90% region of β/α 85.6%; actual coverage of α by nominal level {'0.5': 0.43799999356269836, '0.8': 0.7379999756813049, '0.9': 0.8320000171661377, '0.95': 0.9089999794960022}.
- Full-sequence encoder + Hybrid: coverage of the joint 90% region of β/α 85.9%; actual coverage of α by nominal level {'0.5': 0.4480000138282776, '0.8': 0.7649999856948853, '0.9': 0.8640000224113464, '0.95': 0.9269999861717224}.
- Full-sequence encoder + pure SIR: coverage of the joint 90% region of β/α 85.9%; actual coverage of α by nominal level {'0.5': 0.4560000002384186, '0.8': 0.7739999890327454, '0.9': 0.8679999709129333, '0.95': 0.9240000247955322}.
- Full-sequence encoder + Hybrid (training seed 17): coverage of the joint 90% region of β/α 86.0%; actual coverage of α by nominal level {'0.5': 0.44699999690055847, '0.8': 0.7559999823570251, '0.9': 0.8709999918937683, '0.95': 0.9190000295639038}.

## Choice by validation and neural correction

- Original convolutional encoder + Hybrid: epoch 160 chosen, validation negative ELBO=349.5115; mean absolute correction of log β on the test curves=0.00053.
- Full-sequence encoder + Hybrid: epoch 160 chosen, validation negative ELBO=349.5010; mean absolute correction of log β on the test curves=0.00086.
- Full-sequence encoder + pure SIR: epoch 156 chosen, validation negative ELBO=349.4972; mean absolute correction of log β on the test curves=0.00000.
- Full-sequence encoder + Hybrid (training seed 17): epoch 156 chosen, validation negative ELBO=349.4977; mean absolute correction of log β on the test curves=0.00073.

## How to read the evidence

There is no training on reference answers and no optimization at test time. The results should be judged by the error of the means together with the coverage, not by the correlation alone.
With known fixed ρ and k the task differs from the original three-parameter Colab, so this round cannot be said to explain all errors of the original experiment.
Hybrid training was repeated with seed 17, and both results are reported; misspecification, an unknown reporting factor, and real epidemics still need their own experiments.
If the coverage clearly deviates from 90%, the problem stays marked as unsolved even when the correlation improves.

Checks passed: the means of the simulator and the pure SIR decoder agree, the KL agrees with the PyTorch distributions, the multi-sample objective is indeed the ordinary ELBO, the SIR derivatives agree with finite differences, and inference calls the encoder only once and does not change the weights.

## Stability of the numerical reference

- 501×501, range ±5.0: largest posterior mass at the boundary 7.43e-05.
- 751×751, range ±6.0: largest posterior mass at the boundary 4.49e-08; largest change of a mean relative to the previous grid 0.000335.

## Reproduce

```bash
/opt/anaconda3/envs/epidemic/bin/python train_elbo_only.py --scale 0 --out results_elbo/matched
/opt/anaconda3/envs/epidemic/bin/python train_elbo_only.py --scale 0.5 --out results_elbo/hybrid
/opt/anaconda3/envs/epidemic/bin/python train_elbo_only.py --encoder cnn --scale 0.5 --out results_elbo/cnn_control
/opt/anaconda3/envs/epidemic/bin/python evaluate_elbo_only.py
/opt/anaconda3/envs/epidemic/bin/python summarize_elbo_only.py
```

The complete metrics, with the configuration and weight hash of each model, are in evaluation.json. The models, the training logs, and the data of the figures are kept too.
If the method is changed because of these test data, new held-out data are needed for the evaluation. The old Colab and the uploaded baseline are kept; this round had not been pushed to GitHub at the time.

![Alpha comparison](alpha_comparison.png)

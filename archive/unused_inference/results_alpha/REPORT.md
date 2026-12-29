# α recovery: comparison under the same model and optimization of the posterior

## Design

This is a new two-parameter diagnosis, not a new run of the two earlier Colabs.
Only β and α are inferred; ρ is known and fixed at 0.10, k is known and fixed at 10. The simulator and the pure SIR decoder share the same SIR function, priors, and negative binomial observation model. Population 100,000, 20 initial infections, 120 observed days.

Training 2,000, validation 300, and test 200 simulated curves; 60 epochs of the ordinary ELBO. Pure SIR and hybrid use the same data split. The hybrid keeps the neural correction of β(t) (strength 0.5, residual with 4 dimensions), so it is not a strict comparison under the same model.

Optimization of the posterior: the Gaussian posterior parameters of each curve start from the encoder output and are updated with the same ELBO; all model weights are frozen. It uses 32 Monte Carlo draws and 1,200 steps. For the hybrid, the residual posterior is optimized as well. The true parameters never enter the optimization and serve only for the final evaluation.

## α: results on the same test curves

| Method | Correlation | RMSE | Bias | 90% interval coverage |
|---|---:|---:|---:|---:|
| Pure SIR: direct encoder output | 0.461 | 0.0442 | -0.0090 | 47.5% |
| Pure SIR: posterior optimized curve by curve | 0.906 | 0.0208 | -0.0023 | 88.5% |
| Pure SIR: numerical reference on a grid | 0.909 | 0.0203 | -0.0020 | 91.0% |
| Hybrid: direct encoder output | 0.530 | 0.0447 | -0.0117 | 47.0% |
| Hybrid: posterior optimized curve by curve | 0.900 | 0.0220 | -0.0050 | 81.5% |

The grid uses the constant SIR, so it is not a complete posterior reference for the hybrid. The same number of steps does not mean that the two models have converged to the same degree.

## Independent evaluation data

The existing pure SIR model and the setting of 1,200 steps stay fixed; another 200 curves are generated with the new seed 202, without retraining. These data are not used to choose the model or the number of steps.

| Method | Correlation | RMSE | Bias | 90% interval coverage |
|---|---:|---:|---:|---:|
| encoder direct output | 0.478 | 0.0378 | -0.0055 | 43.0% |
| posterior optimized curve by curve | 0.885 | 0.0197 | -0.0016 | 87.0% |

## Check of the numerical reference

The grid starts at 201×201 with a range of ±4 prior standard deviations and is refined and extended step by step to 901×901 with a range of ±6.
The largest posterior mass at the final boundary is 1.7e-08; relative to the previous grid, the largest absolute change of the posterior means of β, α, R₀ is 3.3e-05. The complete check is saved in diagnostic.json.

## Conclusions and limitations

- The encoder from this small training run does not approximate the posterior under the same model well enough. With the generative model unchanged, optimizing the posterior alone clearly improves the recovery of α, which shows that the approximation error of the inference is an important source of error in this experiment.
- The same model does not mean that the posterior mean of every noisy curve equals the truth; the grid reference still has an error. Its correlation is not a theoretical upper limit.
- Fixed ρ and k are additional known information, so the conclusions cannot be applied directly to the original three-parameter Colab, and they do not prove that the unknown ρ causes all of the earlier errors.
- Curve-by-curve optimization makes inference more expensive; this improvement must not be described as the performance of a single pass of the encoder. How to bring the encoder itself closer to this posterior still needs work.
- This is a small diagnosis with a single training seed; the check on independent data does not replace repeated independent training. The coverage is estimated from 200 curves and still has sampling variation.
- A model should not pass on its correlation alone; RMSE, bias, coverage, and the shape of the posterior have to be checked as well.

## Files and reproduction

```bash
/opt/anaconda3/envs/epidemic/bin/python experiment_alpha.py
/opt/anaconda3/envs/epidemic/bin/python refine_alpha.py --steps 1200 --out results_alpha/refined_long
/opt/anaconda3/envs/epidemic/bin/python refine_alpha.py --checkpoint results_alpha/diagnostic_hybrid.pt --steps 1200 --out results_alpha/refined_hybrid_long
/opt/anaconda3/envs/epidemic/bin/python refine_alpha.py --eval_seed 202 --steps 1200 --out results_alpha/refined_validation
/opt/anaconda3/envs/epidemic/bin/python summarize_alpha.py
```

The models, evaluation samples, and metrics of each group are saved in results_alpha/. Early trials with 400/600 steps are kept too and must not be mixed with the 1,200-step results above. The code aligned with the original Colab and the notebook stay unchanged. This round was not pushed to GitHub at the time.

![Alpha recovery](alpha_recovery.png)

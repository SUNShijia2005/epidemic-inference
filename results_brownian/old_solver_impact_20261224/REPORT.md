# Effect of the old solver on the existing VAE

2026-12-24. From the same 2,048 sets of parameters (seed 1580001), cases are generated with the old 2-step Euler and with an accurate solver and given to the frozen VAE.

| Model | Data | α bias | α RMSE | α coverage | β RMSE | β coverage |
|---|---|---:|---:|---:|---:|---:|
| wake | old solver | −0.0022 | 0.0341 | 88.6% | 0.1339 | 88.2% |
| wake | accurate solver | −0.0040 | 0.0344 | 88.1% | 0.1357 | 87.5% |
| α-priority | old solver | −0.0005 | 0.0337 | 88.9% | 0.1343 | 88.8% |
| α-priority | accurate solver | −0.0025 | 0.0339 | 89.0% | 0.1361 | 88.0% |

**The error of the old solver has little effect on the estimates.** α gets an extra bias of about −0.002, its RMSE rises by less than 1%, and the RMSE of β by about 1.3%.

The median log-likelihood error at the true parameters is 5, which looks large, but a small shift of α and β in the posterior compensates for it, and this shift is far smaller than the width of the posterior. The reason for a new solver is therefore **that α and β then match their definition in the continuous-time SIR model**, not a clear gain in accuracy.

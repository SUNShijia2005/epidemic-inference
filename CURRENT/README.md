# Current results · 2026-10-14

## Web test notebook

For my supervisor: [light notebook](../deliverables/VAE_Colab_Light.ipynb) and [test package](../deliverables/VAE_Test.zip). Upload the archive when the notebook asks for it. The confirmation metrics and the three figures are computed again; the table of differences and verification.json keep the original tolerances and results.

## VAE test package for my supervisor · 2026-11-28

[VAE_Test.zip](../deliverables/VAE_Test.zip) includes a one-page Word guide. In the unpacked folder, run `python run.py` to test one case series, or `python run.py --report` to compute the three result figures of the notebook again.

## Manuscript · 2026-11-24

[Manuscript in English (Word)](../docs/Counts_Only_Epidemic_Inference_Manuscript.docx): Introduction, Methods, experimental design, and existing results, with the limitations in one paragraph at the end. The detailed Colab version is up to date: [original link](https://colab.research.google.com/drive/1Tx0Y_0ytSsuwxHjpK_IyQUL6ZPKCIff-) · [copy of the notebook](../notebooks/Hybrid_SIR_VAE_Project_Report_current.ipynb). Only the manuscript was edited this time; the model and the results did not change.

## New: the sinusoidal and step tests that my supervisor asked for

[β(t) true and estimated curves](figures/04_beta_sine_step.png) · [PDF](figures/04_beta_sine_step.pdf) · [explanation of the results](../results_brownian/beta_shapes_20261014/REPORT.md)

This new figure uses the **default wake model** without retraining, with one example of each shape fixed in advance. Both ends of the sinusoidal curve are overestimated and the jump of the step is smoothed out, so this does not count as successful recovery.

## Earlier parameter recovery figures

- [All parameters: β(0), β(60), α, R(0), R(60)](figures/01_all_parameters.png) · [PDF](figures/01_all_parameters.pdf)
- [R(t) true and estimated curves](figures/02_R_trajectories.png) · [PDF](figures/02_R_trajectories.pdf)
- [α before and after the change](figures/03_alpha_before_after.png) · [PDF](figures/03_alpha_before_after.pdf)

These are results of the latest **α-priority candidate**. The overview uses 4,096 independent confirmation outbreaks. The R curves show the first three outbreaks, fixed in advance. The two β panels are placed side by side, and the overview has no long text at the bottom.

## Conclusions so far

α has an error about 1.23% lower than in the default model, but the estimates still shrink toward the middle. The error of the whole β curve rises slightly, by about 0.14%. This misses the strict requirement, set in advance, that performance must be kept, so the default model was not replaced.

| Same 4,096 outbreaks | Default wake | α-priority candidate |
|---|---:|---:|
| α RMSE | 0.033611 | 0.033197 |
| α 90% interval coverage | 88.45% | 88.87% |
| β whole-path RMSE | 0.124605 | 0.124780 |
| β pointwise 90% interval coverage | 88.61% | 89.18% |

[Experiment index](EXPERIMENTS.md)

Current Word report (keeps the layout of the original): [proposal_draft4_updated.docx](../docs/proposal_draft4_updated.docx).

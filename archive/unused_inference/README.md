# Discontinued attempts at inference

`encoder_posterior.py` uses numerical posteriors of the training curves as a teacher; `refine_alpha.py` optimizes curve by curve at test time. Neither route belongs to the current approach, which uses only the ELBO and one pass of the encoder.

The earlier data are kept in `results_alpha/` and `results_encoder/`; nothing was deleted or changed.
To reproduce the experiments, run from this folder and add the `src/` of the project to the Python search path:

```bash
PYTHONPATH=../../src python encoder_posterior.py --help
```

The archived tests run from the project root: `python archive/unused_inference/tests/check_direct_encoder.py` or `check_alpha_diagnostic.py`.

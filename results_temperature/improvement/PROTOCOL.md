# Temperature posterior improvement protocol

Written before fitting candidates and generating new test data.
Keep the exact temperature law, priors, observation process, encoder architecture and ordinary ELBO unchanged. No parameter labels, posterior teachers, test-time optimization or post-hoc interval inflation.

Compare original seed11 checkpoint with two continuations: fixed original 8000 observations versus 8000 fresh simulated observations each epoch. Both start from the same original checkpoint, use seed 52111, 100 epochs, 8 antithetic ELBO draws, Adam learning rate 0.0002 cosine to 0.00001, batch128, gradient clipping5. Keep original input scaling fixed. Fresh training seeds 52000 through 52099. Simulator parameters are discarded before training.

Choose checkpoints using only original 800-case validation observations (41002), 32 draws seed42002 every10epochs. Final comparison uses five64-draw validation streams 53000..53004 including unchanged original. Save selection and hashes before generating new 2000-case test seed54003. Evaluate all candidates once on this common test, with no further fitting. Display first six cases without selection by quality. Bootstrap paired differences by whole trajectory. Existing test41003 is not used for selection or training. Original default and prior experiment checkpoints remain unchanged.

This experiment addresses generalization/optimization of the Gaussian encoder, not arbitrary unknown temperature laws or cases-only inference. One continuation seed limits conclusions about training variability.

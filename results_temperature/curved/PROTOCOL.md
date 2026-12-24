# Second improvement: posterior family, preregistered before training

Start from improvement/fresh/model.pt. Compare unchanged Gaussian continuation and curved posterior continuation with the same data seeds 60000..60099 (8000 fresh curves per epoch), 100 epochs, 8 antithetic ordinary ELBO draws, batch128, Adam0.0002 cosine to0.00001, training seed60111. Both keep the original scaler. Parent retained as third option. No parameter labels/teacher; same temperature-conditioned SIR generator and decoder; no test-time optimization or manual interval inflation.

Curved posterior changes only latent z0 with a centered quadratic function of base z1,z2. Unit Jacobian gives exact entropy and an analytic KL correction from Gaussian fourth moments. Three bounded coefficients, zero initialization exactly reproduces Gaussian parent. Train new coefficients plus original encoder. Control freezes new coefficients to zero.

Checkpoint selection on observation validation41002 (800 curves), seed42002 and32 draws every10epochs. Final model selection: validation64 draws, streams61010..61014. Save selection and checkpoint hashes BEFORE generating new test62003 (2000 curves). No selection based on old tests41003/54003 or new test. Evaluate all candidates once, paired whole-trajectory bootstrap. Plot first six new test cases, no quality-based selection.

Curved predictive summaries use 4096 deterministic scrambled Sobol normal draws, one encoder pass, no SIR calls or fitting. Check against16384 draws on first16 validation observations before new test. Gaussian control and parent can use exact analytic predictions. Sobol integration error is distinct from posterior uncertainty. One continuation seed; no claim about repeated-training variability or real data.

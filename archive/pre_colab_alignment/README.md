# Epidemic VAE — two architectures

The repository has **two VAEs that work in opposite directions**. Do not mix them.

| | Old: conditional VAE | New: hybrid VAE (current main line) |
|---|---|---|
| encoder | q(z \| θ, x) | q(β, α, ρ \| x) — **the latent space is the parameters** |
| decoder | NN returns the parameters θ | **differentiable SIR + NN residual** — returns the data x |
| Training data | needs (θ, x) pairs (offline simulation ~10h) | needs observations x only, no labels |
| Main script | `vae_full.py` | `sir_hybrid_vae.py` |

The new architecture comes from the discussion with my supervisor in 2026-07: estimate only β and α, and give the decoder two parts, each one a model
(one SIR, one neural network); the low-dimensional latent space contains β and α directly. At this stage it uses the simplest SIR
(one homogeneous population, no age/household structure); PINN is not planned for now.

---

## New architecture (hybrid VAE)

### Files

| File | Purpose |
|---|---|
| `sir_hybrid_vae.py` | model + training + evaluation. Edit this one |
| `check_posterior_vs_grid.py` | 3-parameter numerical reference on a grid; check the convergence of the grid and the agreement of the models before comparing with the VAE posterior |
| `inspect_patterns.py` | look at the patterns in the data: map of the latent space, traversal of the latent dimensions, diagnosis of the black box |
| `results_hybrid/` | current baseline models and figures |

### Scope of the experiments and current documents

`SIR_VAE_report_revised.ipynb` explains the simulation, the inference, and the next diagnosis.
The simulator and the VAE share the SIR model and the negative binomial form, but the current VAE also has a neural correction and learns k;
a strict comparison under the same model should turn the correction off and fix k=10. The current grid script ignores the correction, so its result is not the exact posterior of the complete
hybrid model. The metrics below are earlier records and have to be checked again with the same model, data split, and evaluation.

### Two baseline models

| checkpoint | Case | cover90 | Note |
|---|---|---|---|
| `results_hybrid/sir_final2_model.pt` | data follow the SIR | 89% | corr: β 0.968 / ρ 0.946 / R₀ 0.964 / α 0.771 |
| `results_hybrid/mis_fb_model.pt` | misspecified (intervention in the true β) | 69% | the black-box residual makes up for it, needs `--free_bits 0.5` |

### Reproduce

```bash
PY=/opt/anaconda3/envs/epidemic/bin/python

# Baseline with the correct model (16 minutes on a CPU)
$PY sir_hybrid_vae.py --n_train 16000 --epochs 200 --iwae 5 --patience 30 \
    --out results_hybrid/sir_final2

# Misspecified baseline (8 minutes)
$PY sir_hybrid_vae.py --n_train 8000 --epochs 150 --iwae 5 --patience 25 \
    --misspec 1 --residual_mode beta --free_bits 0.5 --out results_hybrid/mis_fb

# Diagnosis (the default paths already point to the two checkpoints above)
$PY check_posterior_vs_grid.py
$PY inspect_patterns.py --mis_ckpt results_hybrid/mis_fb_model.pt
```

### Earlier observations and explanations still to be verified

1. **A full-covariance q is the key to coverage**. The posterior of (β,α,ρ) is strongly correlated along R₀, and a diagonal Gaussian gives
   the conditional variance, 3.5 times narrower than the true posterior → cover90 is only 6%. With a full Cholesky covariance it jumps to 78%.
   IWAE is a secondary factor (alone it only gives 6%→23%).
2. **α is recovered less well, reason still to be verified**: an earlier grid comparison recorded a posterior sd of about 0.554 for the standardized α and a
   correlation of about 0.77 for the point estimate. These values neither prove a theoretical limit nor rule out problems of the code or the training.
   First finish the strict comparison under the same model, then separate the information in the data from the inference error of the VAE.
3. **Under misspecification `--free_bits 0.5 --anchor 1` is required**: otherwise z_res collapses (the black box learns only one fixed
   average curve), and the constant part of the residual is collinear with β → bias of β −0.053, coverage of R₀ 1.8%. With it, the
   β bias is +0.010 and the RMSE of R₀ goes 0.50→0.17.
4. **`--free_bits` defaults to 0**: when the data follow the SIR model, the black box should not be forced to encode noise. First look at
   `inspect_patterns.py` figure 3(a) for the size of the correction, and turn it on only if there really is misspecification.
5. How to tell that the black box behaves well: the size of the correction is ~0.003 on data from the correct model (silent) and, on misspecified data, ~0.600
   (active), about a hundred times larger; the recovered log β(t) has a pointwise correlation of r≈0.96 with the true intervention curve.

---

## Old architecture (conditional VAE)

`vae_full.py` + `simulate_data/` (age×household tau-leaping simulator) + `check_*.py` diagnostic scripts.
Baseline results `vae_pop80k_*`. For the conclusions, see the proposal and the comments in the diagnostic scripts; not continued at this stage.

`archive/` holds earlier output: `old_vae_runs/` (runs of the old cVAE), `prototypes/` (early prototypes),
`demo_figures/`, `hybrid_dev_runs/` (intermediate experiments of the hybrid architecture, 29 files;
the order `sir_hybrid_* → sir_obs_* → sir_fullcov_* → sir_final_*` reflects the debugging).

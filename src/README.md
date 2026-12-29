# Guide to the current code

Run the scripts from the project root. Start with the [current results](../CURRENT/README.md).

| Task | Entry point |
|---|---|
| Default inference from cases | predict_brownian_beta.py (default joint_iwae_20261013/wake) |
| Priors and simulation | brownian_joint_vae.py, brownian_beta_vae.py |
| Current attention network | brownian_joint_attention.py |
| Conditional posterior and integration | brownian_joint_conditional.py |
| Wake/IWAE loss | brownian_joint_iwae.py |
| Default training and evaluation | train_joint_iwae.py, evaluate_joint_iwae.py |
| Training of the latest candidate | train_alpha_priority.py |
| Evaluation of the candidate and independent confirmation | evaluate_alpha_priority.py, confirm_alpha_priority.py |
| β, α, R overview figure | plot_joint_parameter_summary.py |
| R posterior and curves | plot_reproduction_recovery.py |
| Clean figure of the three parameters | plot_alpha_priority_recovery.py |
| SIR native computation | brownian_joint_elbo.py, brownian_joint_core.cpp |

Programs since December 24, 2026 (more accurate SIR solver):

| Task | Entry point |
|---|---|
| One-stage VAE, new training and evaluation | train_rk4_vae.py, evaluate_rk4_vae.py |
| HMC reference | joint_hmc_rk4.cpp, rk4_posterior.py |
| ABC-MCMC | abc_mcmc.cpp, abc_run.py, abc_study.py |
| Two-stage VAE (case counts only) | counts_vae.py, train_counts_vae.py; shared with the household model: household_vae.py, household_vae2.py |
| Evaluation of the two-stage VAE | evaluate_two_stage_final.py, two_stage_out_of_range.py |
| Household model: what can be estimated | household.py, household_identifiability.py, household_information.py |
| Household model: VAE, HMC, ABC-MCMC | train_household_vae.py, household_hmc.cpp, household_abc.cpp, household_compare.py |
| Two age groups | age.py, age_identifiability.py, age_vae.py, train_age_vae.py, age_compare.py |
| Run all steps in order | household_queue.sh, counts_queue.sh, two_stage_final_queue.sh, age_queue.sh |

C++ parts are compiled automatically on first use, which needs `c++`.

These networks still depend on other, older base modules; do not delete a file because its name looks old. The matching checks are in ../tests/. The earlier complete guide to the code is saved as ../archive/organization_20261013/src__README.md.
